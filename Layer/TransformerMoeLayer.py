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
    
    Supports:
    - Qwen2-style MoE with routed experts + shared experts
    - GQA (Grouped Query Attention) for reduced KV projection
    - Configurable expert intermediate size (for SwiGLU FFN)
    - Top-k expert selection (num_experts_per_tok)
    """
    
    def __init__(self, 
        num_layers: int,
        hidden_size: int,
        sequence_len: int,
        vocab_size: int,
        ep_size: int,
        tp_size: int,
        # MoE-specific parameters
        num_experts: int = 64,              # Total number of routed experts
        num_experts_per_tok: int = 8,       # Top-k experts selected per token
        num_shared_experts: int = 0,        # Number of shared experts (always active)
        moe_intermediate_size: int = None,  # Expert FFN hidden dim (None = 4*H)
        capacity_factor: float = 1.25,
        # Attention parameters
        num_kv_heads: int = None,           # For GQA (None = MHA, same as num_heads)
        num_attention_heads: int = None,    # Number of query heads
        # Legacy parameter (mapped to num_experts_per_tok)
        top_k: int = None,
        # Common parameters
        bytes_per_val: int = 2,
        scale: float = 1):
        
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.bytes_per_val = bytes_per_val
        self.ep_size = ep_size
        self.tp_size = tp_size
        self.scale = scale
        
        # MoE parameters
        self.num_experts = num_experts
        # Support legacy top_k parameter
        self.num_experts_per_tok = top_k if top_k is not None else num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        # Default moe_intermediate_size to 4*hidden_size (standard FFN ratio)
        self.moe_intermediate_size = moe_intermediate_size if moe_intermediate_size is not None else 4 * hidden_size
        self.capacity_factor = capacity_factor
        
        # Attention parameters for GQA
        # Default num_attention_heads to hidden_size // 128 (common head_dim)
        self.num_attention_heads = num_attention_heads if num_attention_heads is not None else hidden_size // 128
        # Default num_kv_heads to num_attention_heads (MHA)
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else self.num_attention_heads
        # Head dimension
        self.head_dim = hidden_size // self.num_attention_heads if self.num_attention_heads > 0 else 128
    
    def _compute_attention_flops(self, num_batches: int) -> int:
        """Compute attention FLOPs with GQA support.
        
        Components:
        - Q projection: 2 * B * S * H * H
        - K projection: 2 * B * S * H * kv_dim (smaller with GQA)
        - V projection: 2 * B * S * H * kv_dim (smaller with GQA)
        - O projection: 2 * B * S * H * H
        - Q @ K^T: 2 * B * S * S * H (per head, summed)
        - attn @ V: 2 * B * S * S * H (per head, summed)
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        
        # KV dimension for GQA
        kv_dim = self.num_kv_heads * self.head_dim
        
        # Projection FLOPs: Q, K, V, O
        # Q: H -> H, K: H -> kv_dim, V: H -> kv_dim, O: H -> H
        proj_flops = 2 * B * S * (H * H + H * kv_dim + H * kv_dim + H * H)
        
        # Attention mechanism FLOPs: Q@K^T and attn@V
        # Each head does: 2*S*S*head_dim for Q@K^T and 2*S*S*head_dim for attn@V
        # Total: num_attention_heads * 2 * 2 * S * S * head_dim = 4 * S * S * H
        attn_flops = 4 * B * S * S * H
        
        total_flops = int(self.scale * (proj_flops + attn_flops))
        
        # In Tensor Parallelism, the work is split across GPUs
        if self.tp_size > 1:
            total_flops = total_flops // self.tp_size
            
        return total_flops
    
    def _compute_router_flops(self, num_batches: int) -> int:
        """Compute router/gating FLOPs.
        
        Router: linear projection from hidden_size to num_experts
        FLOPs = 2 * B * S * H * num_experts
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        
        return int(self.scale * 2 * B * S * H * self.num_experts)
    
    def _compute_expert_flops(self, num_batches: int, num_active_experts: int) -> int:
        """Compute expert FFN FLOPs for SwiGLU.
        
        SwiGLU FFN per expert:
        - Gate projection: 2 * tokens * H * intermediate
        - Up projection: 2 * tokens * H * intermediate  
        - Down projection: 2 * tokens * intermediate * H
        Total per expert: 6 * tokens * H * intermediate
        
        Args:
            num_batches: Number of microbatches
            num_active_experts: Number of experts to compute (routed or shared)
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        I = self.moe_intermediate_size
        
        # SwiGLU: 6 * tokens * H * intermediate per expert
        flops_per_expert = 6 * B * S * H * I
        
        return int(self.scale * num_active_experts * flops_per_expert)
    
    def fwd(self, name="node_fwd", pg_name=None, num_batches=1) -> list[ChakraNode]:
        """Forward pass for MoE Transformer layer.
        
        Flow:
        1. Attention (with GQA) -> TP AllReduce
        2. Router/Gating
        3. [If EP > 1] EP All-to-All Dispatch
        4. Routed Expert FFN
        5. [If shared experts] Shared Expert FFN (parallel, no EP comm)
        6. [If EP > 1] EP All-to-All Combine
        """
        # Tensor sizes for memory estimation
        weight_size = int(12 * self.hidden_size * self.hidden_size * self.bytes_per_val * self.scale)
        activation_size = int(num_batches * self.sequence_len * self.hidden_size * self.bytes_per_val * self.scale)
        tensor_size = weight_size + activation_size

        # ------------------------------------------------------------------
        # 1. Attention block (with GQA support)
        # ------------------------------------------------------------------
        attention_flops = self._compute_attention_flops(num_batches)
        attention_compute = compute(attention_flops, tensor_size, name=f"{name}_attention_compute")

        # ------------------------------------------------------------------
        # 2. TP AllReduce after attention (tensor parallelism for attention)
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[attention_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 3. Router/Gating (token -> expert assignment)
        # ------------------------------------------------------------------
        gating_flops = self._compute_router_flops(num_batches)
        gating_tensor = int(self.scale * self.bytes_per_val * num_batches * self.sequence_len * self.num_experts)
        gating_parents = [attention_allreduce] if attention_allreduce is not None else [attention_compute]
        gating_compute = compute(gating_flops, gating_tensor, parents=gating_parents, name=f"{name}_gating_compute")
        
        # ------------------------------------------------------------------
        # 4. EP All-to-All DISPATCH (tokens -> experts)
        # ------------------------------------------------------------------
        ep_a2a_dispatch = None
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            ep_a2a_dispatch = alltoall(ep_comm_size, pg_name=pg_name, parents=[gating_compute], name=f"{name}_ep_a2a_dispatch")
        
        # ------------------------------------------------------------------
        # 5. Routed Expert FFN compute
        # Each token activates num_experts_per_tok experts
        # With EP, experts are distributed, so each GPU computes ~(top_k / EP) per token
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        if self.ep_size > 1:
            routed_expert_flops = routed_expert_flops // self.ep_size
        routed_expert_parents = [ep_a2a_dispatch] if ep_a2a_dispatch is not None else [gating_compute]
        routed_expert_compute = compute(routed_expert_flops, tensor_size, parents=routed_expert_parents, name=f"{name}_routed_expert_compute")
        
        # ------------------------------------------------------------------
        # 6. Shared Expert FFN compute (always active, no EP communication)
        # Shared experts process ALL tokens, run in parallel with routed experts
        # If TP > 1, shared experts are typically Tensor Parallel
        # ------------------------------------------------------------------
        shared_expert_compute = None
        if self.num_shared_experts > 0:
            shared_expert_flops = self._compute_expert_flops(num_batches, self.num_shared_experts)
            if self.tp_size > 1:
                shared_expert_flops = shared_expert_flops // self.tp_size
            
            # Shared experts depend on gating (for input) but don't need EP dispatch
            shared_expert_compute = compute(shared_expert_flops, tensor_size, parents=[gating_compute], name=f"{name}_shared_expert_compute")
        
        # ------------------------------------------------------------------
        # 7. EP All-to-All COMBINE (results -> original ranks)
        # NOTE: Experts are NOT tensor-parallel, so no TP AllReduce here!
        # Combine only depends on routed experts - shared experts run in parallel
        # and their output is added locally AFTER the combine completes.
        # ------------------------------------------------------------------
        ep_a2a_combine = None
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            ep_a2a_combine = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_combine")

        # Assemble node list in dependency order
        nodes = [attention_compute]
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(gating_compute)
        if ep_a2a_dispatch is not None:
            nodes.append(ep_a2a_dispatch)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        if ep_a2a_combine is not None:
            nodes.append(ep_a2a_combine)

        return nodes


    def bckwd(self, name="node_bckwd", pg_name=None, num_batches=1) -> list[ChakraNode]:
        """Backward pass for MoE Transformer layer.
        
        Flow (reverse of forward):
        1. [If EP > 1] EP A2A grad through combine
        2. Routed Expert FFN backward
        3. [If shared experts] Shared Expert FFN backward
        4. [If EP > 1] EP A2A grad through dispatch
        5. Router/Gating backward
        6. TP AllReduce for attention gradient
        7. Attention backward
        """
        # Tensor sizes
        weight_size = int(12 * self.hidden_size * self.hidden_size * self.bytes_per_val * self.scale)
        activation_size = int(num_batches * self.sequence_len * self.hidden_size * self.bytes_per_val * self.scale)
        tensor_size = weight_size + activation_size
        
        tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
        ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)

        # ------------------------------------------------------------------
        # 1. EP All-to-All backward through combine (grad flows back to experts)
        # ------------------------------------------------------------------
        ep_a2a_grad_combine = None
        if self.ep_size > 1:
            ep_a2a_grad_combine = alltoall(ep_comm_size, pg_name=pg_name, name=f"{name}_ep_a2a_grad_combine")

        # ------------------------------------------------------------------
        # 2. Routed Expert FFN backward (2x forward FLOPs for gradient computation)
        # With EP, experts are distributed, so each GPU computes ~(top_k / EP) per token
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        if self.ep_size > 1:
            routed_expert_flops = routed_expert_flops // self.ep_size
        routed_grad_parents = [ep_a2a_grad_combine] if ep_a2a_grad_combine is not None else None
        routed_expert_compute = compute(2 * routed_expert_flops, tensor_size, parents=routed_grad_parents, name=f"{name}_routed_expert_compute")

        # ------------------------------------------------------------------
        # 3. Shared Expert FFN backward (2x forward FLOPs)
        # ------------------------------------------------------------------
        shared_expert_compute = None
        if self.num_shared_experts > 0:
            shared_expert_flops = self._compute_expert_flops(num_batches, self.num_shared_experts)
            if self.tp_size > 1:
                shared_expert_flops = shared_expert_flops // self.tp_size
                
            # Shared experts backward runs in parallel with routed backward
            shared_grad_parents = [ep_a2a_grad_combine] if ep_a2a_grad_combine is not None else None
            shared_expert_compute = compute(2 * shared_expert_flops, tensor_size, parents=shared_grad_parents, name=f"{name}_shared_expert_compute")

        # ------------------------------------------------------------------
        # 4. EP All-to-All backward through dispatch (grad flows back to original ranks)
        # Only depends on routed experts - shared expert grads are computed locally
        # and combined with routed grads AFTER the dispatch completes.
        # ------------------------------------------------------------------
        ep_a2a_grad_dispatch = None
        if self.ep_size > 1:
            ep_a2a_grad_dispatch = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_grad_dispatch")

        # ------------------------------------------------------------------
        # 5. Router/Gating backward (2x forward FLOPs)
        # Gating grad must wait for both routed and shared expert gradients.
        # ------------------------------------------------------------------
        gating_flops = self._compute_router_flops(num_batches)
        if ep_a2a_grad_dispatch is not None:
            # EP case: wait for dispatch (routed grads) and shared experts if present
            gating_grad_parents = [ep_a2a_grad_dispatch]
            if shared_expert_compute is not None:
                gating_grad_parents.append(shared_expert_compute)
        elif shared_expert_compute is not None:
            # No EP but has shared experts
            gating_grad_parents = [routed_expert_compute, shared_expert_compute]
        else:
            # No EP, no shared experts
            gating_grad_parents = [routed_expert_compute]
        gating_grad_compute = compute(2 * gating_flops, tensor_size, parents=gating_grad_parents, name=f"{name}_gating_grad")

        # ------------------------------------------------------------------
        # 6. TP AllReduce for attention gradient
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[gating_grad_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 7. Attention backward (2x forward FLOPs)
        # ------------------------------------------------------------------
        attention_flops = self._compute_attention_flops(num_batches)
        attention_grad_parents = [attention_allreduce] if attention_allreduce is not None else [gating_grad_compute]
        attention_compute = compute(2 * attention_flops, tensor_size=tensor_size, parents=attention_grad_parents, name=f"{name}_attention_compute")

        # Assemble node list in dependency order
        nodes = []
        if ep_a2a_grad_combine is not None:
            nodes.append(ep_a2a_grad_combine)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        if ep_a2a_grad_dispatch is not None:
            nodes.append(ep_a2a_grad_dispatch)
        nodes.append(gating_grad_compute)
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(attention_compute)

        return nodes
