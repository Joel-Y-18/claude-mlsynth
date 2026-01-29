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

from Layer.Layer import Layer
from utils import allreduce, alltoall, compute
from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
)


class TransformerMoeLayer(Layer):
    """An implementation of a Transformer Mixture of Experts Layer.
       Incomplete.
       TODO: Implement routing
       TODO: Implement imbalanced all-to-all collectives
    """
    
    def __init__(self, 
        num_layers: int,
        hidden_size: int,
        sequence_len: int,
        vocab_size: int,
        ep_size: int,
        tp_size: int,
        top_k: int = 1,
        capacity_factor: float = 1.25,
        bytes_per_val: int = 2,
        scale: float = 1):
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.bytes_per_val = bytes_per_val
        self.ep_size = ep_size
        self.tp_size = tp_size
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.scale = scale
    
    def fwd(self, name="node_fwd", pg_name=None, num_batches=1) -> list[ChakraNode]:
        tensor_size = int((12*self.hidden_size*self.hidden_size*self.bytes_per_val + num_batches*self.sequence_len*self.hidden_size*self.bytes_per_val) * self.scale)

        # ------------------------------------------------------------------
        # 1. Attention block
        # ------------------------------------------------------------------
        attention_flops = int(self.scale * (8 * num_batches*self.sequence_len*self.hidden_size*self.hidden_size + 4*num_batches*self.sequence_len*self.sequence_len*self.hidden_size))
        attention_compute = compute(attention_flops, tensor_size, name=f"{name}_attention_compute")

        # ------------------------------------------------------------------
        # 2. TP AllReduce after attention (tensor parallelism for attention)
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[attention_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 3. Gating (router: token -> expert assignment)
        # ------------------------------------------------------------------
        gating_flops = int(self.scale * 2 * num_batches * self.sequence_len * self.hidden_size)
        gating_tensor = int(self.scale * self.bytes_per_val * num_batches * self.sequence_len * self.hidden_size)
        gating_parents = [attention_allreduce] if attention_allreduce is not None else [attention_compute]
        gating_compute = compute(gating_flops, gating_tensor, parents=gating_parents, name=f"{name}_gating_compute")
        
        # ------------------------------------------------------------------
        # 4. EP All-to-All DISPATCH (tokens -> experts)
        # ------------------------------------------------------------------
        ep_a2a_dispatch = None
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.top_k
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            ep_a2a_dispatch = alltoall(ep_comm_size, pg_name=pg_name, parents=[gating_compute], name=f"{name}_ep_a2a_dispatch")
        
        # ------------------------------------------------------------------
        # 5. Expert FFN compute (after token shuffle)
        # ------------------------------------------------------------------
        ffwd_flops = int(self.scale * 16 * num_batches*self.sequence_len*self.hidden_size*self.hidden_size)
        ffwd_compute_parents = [ep_a2a_dispatch] if ep_a2a_dispatch is not None else [gating_compute]
        ffwd_compute = compute(ffwd_flops, tensor_size, parents=ffwd_compute_parents, name=f"{name}_ffwd_compute")
        
        # ------------------------------------------------------------------
        # 6. EP All-to-All COMBINE (results -> original ranks)
        # NOTE: Experts are NOT tensor-parallel, so no TP AllReduce here!
        # ------------------------------------------------------------------
        ep_a2a_combine = None
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.top_k
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            ep_a2a_combine = alltoall(ep_comm_size, pg_name=pg_name, parents=[ffwd_compute], name=f"{name}_ep_a2a_combine")

        # Assemble node list in dependency order
        nodes = [attention_compute]
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(gating_compute)
        if ep_a2a_dispatch is not None:
            nodes.append(ep_a2a_dispatch)
        nodes.append(ffwd_compute)
        if ep_a2a_combine is not None:
            nodes.append(ep_a2a_combine)

        return nodes


    def bckwd(self, name="node_bckwd", pg_name=None, num_batches=1) -> list[ChakraNode]:
        """
        Backward pass mirrors forward:
        Forward:  Attention -> TP AR -> Gating -> EP A2A dispatch -> FFN -> EP A2A combine
        Backward: EP A2A (grad combine) -> FFN grad -> EP A2A (grad dispatch) -> Gating grad -> TP AR -> Attention grad
        """
        tensor_size = int((12*self.hidden_size*self.hidden_size*self.bytes_per_val + num_batches*self.sequence_len*self.hidden_size*self.bytes_per_val) * self.scale)
        
        tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.top_k
        ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)

        # ------------------------------------------------------------------
        # 1. EP All-to-All backward through combine (grad flows back to experts)
        # ------------------------------------------------------------------
        ep_a2a_grad_combine = None
        if self.ep_size > 1:
            ep_a2a_grad_combine = alltoall(ep_comm_size, pg_name=pg_name, name=f"{name}_ep_a2a_grad_combine")

        # ------------------------------------------------------------------
        # 2. Expert FFN backward
        # ------------------------------------------------------------------
        ffwd_flops = int(self.scale * 16 * num_batches*self.sequence_len*self.hidden_size*self.hidden_size)
        ffwd_grad_parents = [ep_a2a_grad_combine] if ep_a2a_grad_combine is not None else None
        ffwd_compute = compute(2 * ffwd_flops, tensor_size, parents=ffwd_grad_parents, name=f"{name}_ffwd_compute")

        # ------------------------------------------------------------------
        # 3. EP All-to-All backward through dispatch (grad flows back to original ranks)
        # ------------------------------------------------------------------
        ep_a2a_grad_dispatch = None
        if self.ep_size > 1:
            ep_a2a_grad_dispatch = alltoall(ep_comm_size, pg_name=pg_name, parents=[ffwd_compute], name=f"{name}_ep_a2a_grad_dispatch")

        # ------------------------------------------------------------------
        # 4. Gating backward (grad through router)
        # ------------------------------------------------------------------
        gating_grad_parents = [ep_a2a_grad_dispatch] if ep_a2a_grad_dispatch is not None else [ffwd_compute]
        gating_flops = int(self.scale * 2 * num_batches * self.sequence_len * self.hidden_size)
        gating_grad_compute = compute(2 * gating_flops, tensor_size, parents=gating_grad_parents, name=f"{name}_gating_grad")

        # ------------------------------------------------------------------
        # 5. TP AllReduce for attention gradient
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[gating_grad_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 6. Attention backward
        # ------------------------------------------------------------------
        attention_flops = int(self.scale * (8 * num_batches*self.sequence_len*self.hidden_size*self.hidden_size + 4*num_batches*self.sequence_len*self.sequence_len*self.hidden_size))
        attention_grad_parents = [attention_allreduce] if attention_allreduce is not None else [gating_grad_compute]
        attention_compute = compute(2 * attention_flops, tensor_size=tensor_size, parents=attention_grad_parents, name=f"{name}_attention_compute")

        # Assemble node list in dependency order
        nodes = []
        if ep_a2a_grad_combine is not None:
            nodes.append(ep_a2a_grad_combine)
        nodes.append(ffwd_compute)
        if ep_a2a_grad_dispatch is not None:
            nodes.append(ep_a2a_grad_dispatch)
        nodes.append(gating_grad_compute)
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(attention_compute)

        return nodes