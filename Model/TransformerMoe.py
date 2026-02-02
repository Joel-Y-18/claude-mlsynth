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

from Model.Model import Model
from Layer.TransformerMoeLayer import TransformerMoeLayer
from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
    NodeType as ChakraNodeType,
    AttributeProto as ChakraAttr
)


class TransformerMoe(Model):
    """A Transformer model with Mixture of Experts (MoE) layers.
    
    Supports Qwen2-style MoE architecture with:
    - Configurable number of routed experts
    - Shared experts (always active)
    - GQA (Grouped Query Attention)
    - Configurable expert intermediate size
    """
    
    def __init__(self, 
        num_layers: int, 
        hidden_size: int, 
        sequence_len: int, 
        vocab_size: int, 
        batch_size: int, 
        bytes_per_val: int,
        ep_size: int,
        tp_size: int,
        # MoE-specific parameters
        num_experts: int = 64,
        num_experts_per_tok: int = 8,
        num_shared_experts: int = 0,
        moe_intermediate_size: int = None,
        capacity_factor: float = 1.25,
        # EP communication type
        ep_comm_type: str = "alltoall",  # "alltoall" or "p2p"
        # Token distribution parameters
        token_distribution: str = "uniform",      # "uniform" or "file"
        token_distribution_file: str = None,      # Path to traffic_matrix.json
        token_distribution_alpha: float = 100.0,  # Dirichlet alpha for "uniform"
        # EP routing parameters
        ep_routing: str = "direct",               # "direct" (default) or "multi_hop"
        ep_routes_file: str = None,               # Path to pre-computed routes JSON
        # Attention parameters
        num_attention_heads: int = None,
        num_kv_heads: int = None,
        # Common parameters
        scale: float = 1,
        name: str = "moe-transformer"):
        
        self.name = name
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.bytes_per_val = bytes_per_val
        self.ep_size = ep_size
        self.tp_size = tp_size
        self.scale = scale
        
        # MoE parameters
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.moe_intermediate_size = moe_intermediate_size if moe_intermediate_size is not None else 4 * hidden_size
        self.capacity_factor = capacity_factor
        self.ep_comm_type = ep_comm_type
        
        # Token distribution parameters
        self.token_distribution = token_distribution
        self.token_distribution_file = token_distribution_file
        self.token_distribution_alpha = token_distribution_alpha
        
        # EP routing parameters
        self.ep_routing = ep_routing
        self.ep_routes_file = ep_routes_file
        
        # Attention parameters
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        
        # Estimate total parameters
        # This is a rough estimate for MoE models
        # Dense params: 12 * L * H^2 (attention + FFN per layer)
        # MoE params: num_experts * 3 * H * moe_intermediate (gate + up + down per expert)
        # Shared expert params: num_shared_experts * 3 * H * moe_intermediate
        expert_params = num_experts * 3 * hidden_size * self.moe_intermediate_size
        shared_params = num_shared_experts * 3 * hidden_size * self.moe_intermediate_size
        attention_params = 4 * hidden_size * hidden_size  # Q, K, V, O projections
        self.num_params = num_layers * (attention_params + expert_params + shared_params)

        # Model is composed of layers
        self.layers = []
        
        for i in range(num_layers):
            self.layers.append(
                TransformerMoeLayer(
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                    sequence_len=sequence_len,
                    vocab_size=vocab_size,
                    ep_size=ep_size,
                    tp_size=tp_size,
                    # MoE parameters
                    num_experts=num_experts,
                    num_experts_per_tok=num_experts_per_tok,
                    num_shared_experts=num_shared_experts,
                    moe_intermediate_size=self.moe_intermediate_size,
                    capacity_factor=capacity_factor,
                    ep_comm_type=ep_comm_type,
                    # Token distribution parameters
                    token_distribution=token_distribution,
                    token_distribution_file=token_distribution_file,
                    token_distribution_alpha=token_distribution_alpha,
                    # EP routing parameters
                    ep_routing=ep_routing,
                    ep_routes_file=ep_routes_file,
                    # Attention parameters
                    num_attention_heads=num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    # Common parameters
                    bytes_per_val=bytes_per_val,
                    scale=scale
                )
            )
    
    def fwd(self, name, npu_id, layer, num_batches, pg_name=None, ep_group=None) -> list[ChakraNode]:
        return self.layers[layer].fwd(name=name, num_batches=num_batches, pg_name=pg_name,
                                       npu_id=npu_id, ep_group=ep_group, layer=layer)
    
    def bckwd(self, name, npu_id, layer, num_batches, pg_name=None, ep_group=None) -> list[ChakraNode]:
        return self.layers[layer].bckwd(name=name, num_batches=num_batches, pg_name=pg_name,
                                         npu_id=npu_id, ep_group=ep_group, layer=layer)

    # Getter methods (matching Transformer interface for orchestrator compatibility)
    def get_num_params(self) -> int:
        return self.num_params
    
    def get_num_layers(self) -> int:
        return self.num_layers

    def get_name(self) -> str:
        return self.name

    def get_hidden_size(self) -> int:
        return self.hidden_size

    def get_sequence_len(self) -> int:
        return self.sequence_len

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_bytes_per_val(self) -> int:
        return self.bytes_per_val

    def get_tp_size(self) -> int:
        return self.tp_size

    def get_ep_size(self) -> int:
        return self.ep_size

    def get_scale(self) -> float:
        return self.scale

    def get_layers(self) -> list[TransformerMoeLayer]:
        return self.layers
    
    # MoE-specific getters
    def get_num_experts(self) -> int:
        return self.num_experts
    
    def get_num_experts_per_tok(self) -> int:
        return self.num_experts_per_tok
    
    def get_num_shared_experts(self) -> int:
        return self.num_shared_experts
    
    def get_moe_intermediate_size(self) -> int:
        return self.moe_intermediate_size
