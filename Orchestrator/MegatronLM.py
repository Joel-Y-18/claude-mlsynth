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
        self.ep_size = config["parallelism"].get("ep_size", 1)
        self.num_npus = self.dp_size * self.pp_size * self.tp_size
        self.num_microbatches = config["model"]["num_microbatches"]
        self.scale = config["model"]["scale"]
        
        # Compute EP groups based on topology
        # EP groups span TP dimension and potentially DP dimension
        # For EP=16 with TP=4, DP=4, each EP group contains all GPUs in a PP stage
        self.ep_groups = self._compute_ep_groups()

    def _compute_ep_groups(self):
        """Compute EP group membership for each GPU.
        
        EP groups span TP and potentially DP dimensions within the same PP stage.
        For EP=16 with TP=4, DP=4, PP=1: EP group = all 16 GPUs
        For EP=4 with TP=4, DP=4, PP=1: 4 EP groups of 4 GPUs each (same as TP groups)
        
        Returns:
            dict mapping npu_id -> list of npu_ids in the same EP group
        """
        ep_groups = {}
        
        if self.ep_size <= 1:
            return ep_groups
        
        # For each PP stage, form EP groups
        for pp_stage in range(self.pp_size):
            # All GPUs in this PP stage
            gpus_in_stage = []
            for dp_group in range(self.dp_size):
                for tp_shard in range(self.tp_size):
                    npu_id = dp_group * (self.pp_size * self.tp_size) + (pp_stage * self.tp_size) + tp_shard
                    gpus_in_stage.append(npu_id)
            
            # Form EP groups from GPUs in this stage
            # Simple approach: contiguous groups of ep_size GPUs
            for i in range(0, len(gpus_in_stage), self.ep_size):
                ep_group = gpus_in_stage[i:i + self.ep_size]
                for npu_id in ep_group:
                    ep_groups[npu_id] = ep_group
        
        return ep_groups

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
                    fwd_first_ep_nodes = {}  # Track first EP dispatch in forward (for MoE with TP=1)
                    bwd_last_nonpp_comm_nodes = {}  # Track last non-PP comm in backward (TP or EP)
                    bwd_last_ep_nodes = {}  # Track ALL EP grad_dispatch nodes from last BWD layer (for MoE with TP=1)
                    fwd_last_comp_per_microbatch = {}
                    fwd_full_completion_per_microbatch = {}  # Track full forward completion (PP SEND or sync)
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
                    prev_inter_batch_compute = None  # Track compute nodes for inter-batch overlap
                    for b in range(self.num_microbatches):
                        rcv_node = None

                        if pp_stage != 0 and self.pp_size > 1:
                            # Prefetch RECV: in prefill, wait for previous FWD's FULL completion (sync node).
                            # This ensures all EP combine communication is done before receiving next microbatch.
                            # In steady state, anchor to BWD[b - offset - 1].
                            rcv_parents = [p for p in [prev_rcv] if p is not None]
                            if b > 0:
                                if b <= offset:
                                    # Use full completion (sync node), not just compute nodes
                                    prev_fwd_sync = fwd_full_completion_per_microbatch.get(b - 1)
                                    if prev_fwd_sync is not None:
                                        rcv_parents.append(prev_fwd_sync)
                            rcv_node = receive(npu_id - self.tp_size, npu_id, pp_comm_size, parents=rcv_parents if rcv_parents else None, name=f"COMM_RECV_NODE_FWD_b{b}_dp{dp_group}pp{pp_stage}tp{tp_shard}")
                            nodes[npu_id].append(rcv_node)
                            prev_rcv = rcv_node
                            fwd_rcv_nodes[b] = rcv_node
                        
                        prev_last_compute = None  # Track last compute nodes for inter-batch overlap
                        for layer in range(layers_per_pipeline_stage):
                            current_layer = pp_stage * layers_per_pipeline_stage + layer
                            ep_group = self.ep_groups.get(npu_id)
                            cmp_nodes, last_compute_nodes = self.model.fwd(name=f"COMP_NODE_FWD_b{b}", npu_id=npu_id, layer=current_layer, num_batches=B/self.num_microbatches, pg_name=f"tp_{tp_group}", ep_group=ep_group)
                            if layer == 0:
                                # First layer of batch: depend on prev batch's compute nodes
                                # (allows overlapping prev batch's combine comm with this batch's attention)
                                inter_batch_deps = prev_inter_batch_compute if prev_inter_batch_compute else []
                                add_dependencies(cmp_nodes[0], [rcv_node] + inter_batch_deps)
                                fwd_first_comp_nodes[b] = cmp_nodes[0]
                                # Track first TP AllReduce (cmp_nodes[1] if TP > 1)
                                if self.tp_size > 1:
                                    fwd_first_tp_nodes[b] = cmp_nodes[1]
                                # Track ALL EP dispatch nodes for MoE when TP=1
                                # When TP=1: [attn_compute, gating_compute, ep_dispatch_send_*, ep_dispatch_recv_*, routed_expert, ...]
                                # ALL EP dispatch nodes need PP dependency as synchronization point
                                elif is_moe and self.ep_size > 1 and len(cmp_nodes) > 2:
                                    # Find all EP dispatch nodes (everything with "ep_dispatch" in name)
                                    ep_dispatch_nodes = [n for n in cmp_nodes[2:] if "ep_dispatch" in n.name]
                                    if ep_dispatch_nodes:
                                        fwd_first_ep_nodes[b] = ep_dispatch_nodes
                            else:
                                # Subsequent layers: depend on prev layer's sync node (all recvs complete)
                                add_dependencies(cmp_nodes[0], [prev_comp])
                            for node in cmp_nodes:
                                nodes[npu_id].append(node)
                            # For intra-batch (next layer), use sync node (cmp_nodes[-1])
                            prev_comp = cmp_nodes[-1]
                            # Track last compute for inter-batch overlap
                            prev_last_compute = last_compute_nodes
                        
                        # For inter-batch: next batch depends on compute nodes (allows comm overlap)
                        fwd_last_comp_per_microbatch[b] = prev_last_compute
                        # Update inter-batch compute dependency for next batch
                        prev_inter_batch_compute = prev_last_compute
                        
                        # Track full forward completion as the sync node (prev_comp)
                        # Both SEND_FWD and RECV_BCKWD will depend on this same sync node
                        fwd_full_completion_per_microbatch[b] = prev_comp
                        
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
                            ep_group = self.ep_groups.get(npu_id)
                            bck_cmp_nodes, bck_last_compute_nodes = self.model.bckwd(name=f"COMP_NODE_BCKWD_b{b}", npu_id=npu_id, layer=current_layer, num_batches=B/self.num_microbatches, pg_name=f"tp_{tp_group}", ep_group=ep_group)
                            if layer == 0:
                                # First layer of backward: depend on:
                                # 1. bck_rcv_node (RECV_BCKWD)
                                # 2. fwd_snd_node (SEND_FWD of corresponding forward) - both SEND and RECV depend on sync
                                # 3. fwd_compute_deps (for inter-batch overlap)
                                # 4. prev_bck_comp (previous backward)
                                fwd_compute_deps = fwd_last_comp_per_microbatch[b] if fwd_last_comp_per_microbatch[b] else []
                                target_fwd = b + offset - 1
                                fwd_snd_dep = fwd_snd_nodes.get(target_fwd) if target_fwd < self.num_microbatches else None
                                bck_deps = [bck_rcv_node, fwd_snd_dep] + fwd_compute_deps + [prev_bck_comp]
                                bck_deps = [d for d in bck_deps if d is not None]  # Filter None values
                                add_dependencies(bck_cmp_nodes[0], bck_deps)
                                # Track first TP AllReduce (bck_cmp_nodes[1] if TP > 1)
                                if self.tp_size > 1:
                                    bwd_first_tp_nodes[b] = bck_cmp_nodes[1]
                                # Track first EP collective for MoE (bck_cmp_nodes[0] is ep_a2a_grad_combine)
                                if is_moe:
                                    bwd_first_ep_nodes[b] = bck_cmp_nodes[0]
                            else:
                                add_dependencies(bck_cmp_nodes[0], [prev_bck_comp])
                            
                            # Track ALL EP grad_dispatch nodes from the LAST backward layer (for MoE)
                            # These are needed for FWD PP_RECV dependencies to ensure EP is done before PP
                            if layer == layers_per_pipeline_stage - 1 and is_moe and self.ep_size > 1:
                                ep_grad_dispatch_nodes = [n for n in bck_cmp_nodes if "ep_grad_dispatch" in n.name]
                                if ep_grad_dispatch_nodes:
                                    bwd_last_ep_nodes[b] = ep_grad_dispatch_nodes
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
                            deps = []
                            # Depend on last non-PP comm (TP AllReduce or EP A2A) - works for TP>1
                            target_node = bwd_last_nonpp_comm_nodes.get(target_b)
                            if target_node is not None:
                                deps.append(target_node)
                            # Also depend on ALL EP grad_dispatch nodes from last BWD layer (for MoE)
                            # This ensures EP is done before PP can start for reconfiguration
                            ep_nodes = bwd_last_ep_nodes.get(target_b)
                            if ep_nodes:
                                deps.extend(ep_nodes)
                            if deps:
                                add_dependencies(rcv_node, deps)

                    # 2. Backward Receive Dependencies
                    for b, rcv_node in bwd_rcv_nodes.items():
                        # Recv Bwd[b] depends on Fwd[b + offset - 1]'s FULL completion
                        # (PP SEND or sync node, not just compute - backward needs forward to finish)
                        target_fwd = b + offset - 1
                        if target_fwd < self.num_microbatches:
                            # Steady state: anchor to full forward completion (PP SEND or sync)
                            fwd_completion = fwd_full_completion_per_microbatch.get(target_fwd)
                            if fwd_completion:
                                add_dependencies(rcv_node, [fwd_completion])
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
                    
                    # 3b. First EP Dispatch Dependencies (MoE with TP=1)
                    # When TP=1, EP dispatch replaces TP AllReduce as the synchronization point.
                    # Ensures EP doesn't start while PP from previous microbatches is still in flight.
                    # ALL EP dispatch nodes (sends AND recvs) need these dependencies.
                    for b, ep_dispatch_list in fwd_first_ep_nodes.items():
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
                            # Add dependencies to ALL EP dispatch nodes (sends and recvs)
                            for ep_node in ep_dispatch_list:
                                add_dependencies(ep_node, deps)
                    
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

