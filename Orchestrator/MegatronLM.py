# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from Model.Model import Model
from Orchestrator.Orchestrator import Orchestrator
from utils import add_dependencies, allreduce, receive, send
from chakra.schema.protobuf.et_def_pb2 import (
    GlobalMetadata,
)


class MegatronLM(Orchestrator):
    def __init__(self, 
        model: Model,
        config):
        self.model = model
        self.dp_size = config["parallelism"]["dp_size"]
        self.pp_size = config["parallelism"]["pp_size"]
        self.tp_size = config["parallelism"]["tp_size"]
        self.num_npus = self.dp_size * self.pp_size * self.tp_size
        self.num_microbatches = config["model"]["num_microbatches"]
        self.scale = config["model"]["scale"]

    def generate_comm_groups(self):
        comm_groups = defaultdict(list)

        # generate comm groups for data parallel groups        
        for dp_group in range(self.dp_size):
            for pp_stage in range(self.pp_size):
                for tp_shard in range(self.tp_size):
                    # dp all-reduce group consists of all ranks that share the same pipeline stage and tensor parallel shard
                    npu_id = dp_group * (self.pp_size * self.tp_size) + (pp_stage * self.tp_size) + tp_shard
                    pp_name = "" if self.pp_size <= 1 else f"pp_{pp_stage}"
                    tp_name = "" if self.tp_size <= 1 else f"_tp_{tp_shard}"
                    comm_groups[f"{pp_name}{tp_name}"].append(npu_id)
        
        # generate comm groups for each tensor parallel group
        if self.tp_size > 1:
            for tp_group in range(self.num_npus // self.tp_size):
                tp_comm_group = []
                base = tp_group * self.tp_size
                for npu in range(self.tp_size):
                    npu_id = base + npu
                    tp_comm_group.append(npu_id)
                comm_groups[f"tp_{tp_group}"] = tp_comm_group
        return comm_groups

    def exec(self) -> dict:
        num_params = self.model.num_params
        B = self.model.get_batch_size()
        S = self.model.get_sequence_len()
        d = self.model.get_hidden_size()
        b = self.model.get_bytes_per_val()

        layers_per_pipeline_stage = self.model.get_num_layers() // self.pp_size
        pp_comm_size = int((B*S*d*b * self.scale) / self.num_microbatches)
        dp_comm_size = int(self.scale * num_params * b / self.tp_size / self.pp_size)

        # print(f"Num params: {num_params:,.2f}")
        # print(f"Pipeline comm size: {pp_comm_size / 1024 / 1024:,.2f} MB")
        # print(f"DP comm size: {dp_comm_size / 1024 / 1024 / 1024:,.2f} GB")

        nodes = defaultdict(list)

        for dp_group in range(self.dp_size):
            #print(f"------------ DP GROUP {dp_group} ------------")
            for pp_stage in range(self.pp_size):
                for tp_shard in range(self.tp_size):
                    npu_id = dp_group * (self.pp_size * self.tp_size) + (pp_stage * self.tp_size) + tp_shard
                    tp_group = npu_id // self.tp_size
                    nodes[npu_id].append(GlobalMetadata(version="0.0.4"))
                    # print(f"NPU {npu_id} - dp group: {dp_group}, pp stage: {pp_stage}, tp shard: {tp_shard}")
                    
                    # Trackers for 1F1B dependency enforcement
                    fwd_rcv_nodes = {}
                    bwd_rcv_nodes = {}
                    fwd_snd_nodes = {}
                    bwd_snd_nodes = {}
                    fwd_first_tp_nodes = {}
                    fwd_first_comp_nodes = {}
                    bwd_first_tp_nodes = {}
                    bwd_first_ep_nodes = {}  # Track first EP collective in backward (for MoE)
                    bwd_last_nonpp_comm_nodes = {}  # Track last non-PP comm in backward (TP or EP)
                    fwd_last_comp_per_microbatch = {}
                    bwd_last_comp_per_microbatch = {}
                    
                    # Check if model is MoE (has EP dimension)
                    is_moe = hasattr(self.model, 'get_ep_size') and self.model.get_ep_size() > 1

                    # ---------------------------
                    # 1F1B Dependency Anchoring
                    # ---------------------------
                    offset = (self.pp_size - 1 - pp_stage) * 2 + 1

                    # -------------
                    # Forward pass
                    # -------------
                    prev_rcv = None
                    prev_comp = None
                    for b in range(self.num_microbatches):
                        rcv_node = None

                        if pp_stage != 0 and self.pp_size > 1:
                            # Prefetch RECV: in prefill, wait for previous FWD's last TP.
                            # In steady state, anchor to BWD[b - offset - 1].
                            rcv_parents = [p for p in [prev_rcv] if p is not None]
                            if b > 0:
                                if b <= offset:
                                    prev_fwd_last = fwd_last_comp_per_microbatch.get(b - 1)
                                    if prev_fwd_last is not None:
                                        rcv_parents.append(prev_fwd_last)
                            rcv_node = receive(npu_id - self.tp_size, npu_id, pp_comm_size, parents=rcv_parents if rcv_parents else None, name=f"COMM_RECV_NODE_FWD_b{b}_dp{dp_group}pp{pp_stage}tp{tp_shard}")
                            nodes[npu_id].append(rcv_node)
                            prev_rcv = rcv_node
                            fwd_rcv_nodes[b] = rcv_node
                        
                        for layer in range(layers_per_pipeline_stage):
                            current_layer = pp_stage * layers_per_pipeline_stage + layer
                            cmp_nodes = self.model.fwd(name=f"COMP_NODE_FWD_b{b}", npu_id=npu_id, layer=current_layer, num_batches=B/self.num_microbatches, pg_name=f"tp_{tp_group}")
                            if layer == 0:
                                add_dependencies(cmp_nodes[0], [rcv_node, prev_comp])
                                fwd_first_comp_nodes[b] = cmp_nodes[0]
                                # Track first TP AllReduce (cmp_nodes[1] if TP > 1)
                                if self.tp_size > 1:
                                    fwd_first_tp_nodes[b] = cmp_nodes[1]
                            else:
                                add_dependencies(cmp_nodes[0], [prev_comp])
                            for node in cmp_nodes:
                                nodes[npu_id].append(node)
                            prev_comp = cmp_nodes[-1]
                        
                        fwd_last_comp_per_microbatch[b] = prev_comp
                        
                        if pp_stage != self.pp_size - 1 and self.pp_size > 1:
                            snd_node = send(npu_id, npu_id + self.tp_size, pp_comm_size, parents=[prev_comp], name=f"COMM_SEND_NODE_FWD_b{b}_dp{dp_group}pp{pp_stage}tp{tp_shard}")
                            nodes[npu_id].append(snd_node)                
                            fwd_snd_nodes[b] = snd_node                

                    # -------------
                    # Backward pass
                    # -------------
                    prev_bck_comp = None
                    prev_bck_rcv = None  # Track previous BWD RECV separately from FWD RECVs
                    for b in range(self.num_microbatches):
                        bck_rcv_node = None
                        if pp_stage != self.pp_size - 1 and self.pp_size > 1:
                            # BWD RECV depends on previous BWD RECV (not FWD RECV!) to maintain ordering
                            # The 1F1B anchoring dependencies will control when BWD actually starts
                            bck_rcv_node = receive(npu_id + self.tp_size, npu_id, pp_comm_size, parents=[prev_bck_rcv], name=f"COMM_RECV_NODE_BCKWD_b{b}_dp{dp_group}pp{pp_stage}tp{tp_shard}")
                            nodes[npu_id].append(bck_rcv_node)
                            prev_bck_rcv = bck_rcv_node  # Update BWD RECV chain
                            bwd_rcv_nodes[b] = bck_rcv_node
                        
                        for layer in range(layers_per_pipeline_stage):
                            current_layer = pp_stage * layers_per_pipeline_stage + layer
                            bck_cmp_nodes = self.model.bckwd(name=f"COMP_NODE_BCKWD_b{b}", npu_id=npu_id, layer=current_layer, num_batches=B/self.num_microbatches, pg_name=f"tp_{tp_group}")
                            if layer == 0:
                                add_dependencies(bck_cmp_nodes[0], [bck_rcv_node, fwd_last_comp_per_microbatch[b], prev_bck_comp])
                                # Track first TP AllReduce (bck_cmp_nodes[1] if TP > 1)
                                if self.tp_size > 1:
                                    bwd_first_tp_nodes[b] = bck_cmp_nodes[1]
                                # Track first EP collective for MoE (bck_cmp_nodes[0] is ep_a2a_grad_combine)
                                if is_moe:
                                    bwd_first_ep_nodes[b] = bck_cmp_nodes[0]
                            else:
                                add_dependencies(bck_cmp_nodes[0], [prev_bck_comp])
                            for node in bck_cmp_nodes:
                                nodes[npu_id].append(node)
                            prev_bck_comp = bck_cmp_nodes[-1]
                        
                        bwd_last_comp_per_microbatch[b] = prev_bck_comp
                        # Track last non-PP comm node (could be TP AllReduce or EP All-to-All)
                        # Search backwards through nodes to find the last comm (allreduce or a2a)
                        for node in reversed(bck_cmp_nodes):
                            if 'allreduce' in node.name or 'a2a' in node.name:
                                bwd_last_nonpp_comm_nodes[b] = node
                                break
                        
                        if pp_stage != 0 and self.pp_size > 1:
                            bck_snd_node = send(npu_id, npu_id - self.tp_size, pp_comm_size, parents=[prev_bck_comp], name=f"COMM_SEND_NODE_BCKWD_b{b}_dp{dp_group}pp{pp_stage}tp{tp_shard}")
                            nodes[npu_id].append(bck_snd_node)
                            bwd_snd_nodes[b] = bck_snd_node

                    # 1. Forward Receive Prefetch Dependencies
                    # In steady state, Recv Fwd[b] should wait for Bwd[b-offset-1]'s last non-PP comm (TP or EP).
                    # This ensures uniform dimension transition: all systems do PP->TP/EP at the same point.
                    for b, rcv_node in fwd_rcv_nodes.items():
                        if b > offset:
                            target_b = b - offset - 1
                            # Depend on the last non-PP comm (TP AllReduce or EP A2A)
                            target_node = bwd_last_nonpp_comm_nodes.get(target_b)
                            if target_node is not None:
                                add_dependencies(rcv_node, [target_node])

                    # 2. Backward Receive Dependencies
                    for b, rcv_node in bwd_rcv_nodes.items():
                        # Recv Bwd[b] depends on Fwd[b + offset - 1]
                        target_fwd = b + offset - 1
                        if target_fwd < self.num_microbatches:
                            # Steady state: anchor to forward completion
                            add_dependencies(rcv_node, [fwd_last_comp_per_microbatch.get(target_fwd)])
                        else:
                            # Tail phase: anchor to previous backward completion
                            # RECV Bwd[b] should wait for Bwd[b-1] to complete
                            if b > 0:
                                add_dependencies(rcv_node, [bwd_last_comp_per_microbatch.get(b - 1)])
                    
                    # 3. First TP AllReduce Dependencies
                    # Ensures TP doesn't start while PP is still in flight
                    # In 1F1B steady state: Fwd[b] comes after Bwd[b-offset]
                    # First TP of Fwd[b] depends on:
                    #   - Bwd[b-offset]'s PP Send
                    for b, first_tp in fwd_first_tp_nodes.items():
                        deps = []
                        if b < offset:
                            # Prefill: Previous op is Fwd[b-1]
                            if b > 0:
                                deps.append(fwd_snd_nodes.get(b-1))
                        else:
                            # Steady State: Previous op is Bwd[b-offset]
                            bwd_idx = b - offset
                            deps.append(bwd_snd_nodes.get(bwd_idx))
                            # Also depend on Recv of next Fwd (triggered at same time)
                            deps.append(fwd_rcv_nodes.get(b+1))
                        # Filter None values
                        deps = [d for d in deps if d is not None]
                        if deps:
                            add_dependencies(first_tp, deps)
                    
                    # For Bwd: Bwd[b] comes after Fwd[b+offset-1] in the schedule
                    # First TP of Bwd[b] depends on Fwd[b+offset-1]'s PP Send
                    # AND on the prefetched Fwd's PP Recv (FWD_{b+offset} is prefetched when BWD_b starts)
                    for b, first_tp in bwd_first_tp_nodes.items():
                        deps = []
                        fwd_idx = b + offset - 1
                        deps.append(fwd_snd_nodes.get(fwd_idx))
                        # Also depend on prefetched Fwd's PP Recv (FWD_{b+offset} is prefetched at same time)
                        # This ensures uniform PP -> TP/EP transition for reconfiguration
                        deps.append(fwd_rcv_nodes.get(b + offset))
                        # Filter None values
                        deps = [d for d in deps if d is not None]
                        if deps:
                            add_dependencies(first_tp, deps)
                    
                    # For MoE Bwd: First EP collective (ep_a2a_grad_combine) also needs to
                    # depend on the prefetched FWD PP Recv for uniform PP->EP transition
                    for b, first_ep in bwd_first_ep_nodes.items():
                        deps = []
                        fwd_idx = b + offset - 1
                        deps.append(fwd_snd_nodes.get(fwd_idx))
                        # Also depend on prefetched Fwd's PP Recv (FWD_{b+offset} is prefetched at same time)
                        # This ensures uniform PP -> EP transition for reconfiguration
                        fwd_rcv = fwd_rcv_nodes.get(b + offset)
                        deps.append(fwd_rcv)
                        # Filter None values
                        deps = [d for d in deps if d is not None]
                        if deps:
                            add_dependencies(first_ep, deps)

                    # 4. Forward Compute Dependencies
                    # Ensure Fwd[b] compute waits on Bwd[b-offset] completion.
                    for b, first_comp in fwd_first_comp_nodes.items():
                        if b >= offset:
                            target_b = b - offset
                            target_node = bwd_last_comp_per_microbatch.get(target_b)
                            if target_node is not None:
                                add_dependencies(first_comp, [target_node])

                    if self.dp_size > 1:
                        pp_name = "" if self.pp_size <= 1 else f"pp_{pp_stage}"
                        tp_name = "" if self.tp_size <= 1 else f"_tp_{tp_shard}"
                        last_b = self.num_microbatches - 1
                        dp_parents = [prev_bck_comp, bwd_snd_nodes.get(last_b)]
                        dp_parents = [p for p in dp_parents if p is not None]
                        dp_comm_node = allreduce(
                            dp_comm_size,
                            parents=dp_parents,
                            pg_name=f"{pp_name}{tp_name}",
                            name=f"COMM_COLL_NODE_DP_All-Reduce_dp{dp_group}pp{pp_stage}tp{tp_shard}",
                        )
                        nodes[npu_id].append(dp_comm_node)
        return nodes

