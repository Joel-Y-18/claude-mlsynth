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
from utils import allreduce, alltoall, compute, send, receive
from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
)
from typing import List, Optional, Dict, Tuple
import numpy as np
import json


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
        # EP communication type
        ep_comm_type: str = "alltoall",     # "alltoall" or "p2p"
        # Token distribution parameters
        token_distribution: str = "uniform",      # "uniform" or "file"
        token_distribution_file: str = None,      # Path to traffic_matrix.json
        token_distribution_alpha: float = 100.0,  # Dirichlet alpha for "uniform" (higher = less variance)
        # EP routing parameters
        ep_routing: str = "direct",               # "direct" (default) or "multi_hop"
        ep_routes_file: str = None,               # Path to pre-computed routes JSON (required if ep_routing="multi_hop")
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
        
        # EP communication type: "alltoall" (collective) or "p2p" (point-to-point)
        self.ep_comm_type = ep_comm_type
        
        # Token distribution parameters
        self.token_distribution = token_distribution
        self.token_distribution_alpha = token_distribution_alpha
        self.external_matrix = None
        
        # Load external distribution file if specified
        if token_distribution == "file" and token_distribution_file:
            self._load_distribution_file(token_distribution_file)
        
        # EP routing mode
        self.ep_routing = ep_routing  # "direct" or "multi_hop"
        self.ep_routes = None  # Pre-computed routes from external file
        
        # Load routes if using multi-hop routing
        if ep_routing == "multi_hop":
            if ep_routes_file:
                self._load_ep_routes(ep_routes_file)
            else:
                print("Warning: ep_routing='multi_hop' but no ep_routes_file specified, falling back to direct")
                self.ep_routing = "direct"
        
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
    
    def _load_distribution_file(self, filepath: str) -> None:
        """Load external token distribution matrix from traffic_matrix.json.
        
        The file format is:
        {
            "traffic_matrices": {
                "all_steps": [[src_rank][dst_expert] = token_count, ...],
                ...
            }
        }
        
        Args:
            filepath: Path to traffic_matrix.json file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Try different bucket names in order of preference
            traffic_matrices = data["traffic_matrices"]
            bucket_names = ["all_iterations", "all_steps", "steps_1_100"]
            matrix = None
            used_bucket = None
            
            for bucket in bucket_names:
                if bucket in traffic_matrices:
                    matrix = np.array(traffic_matrices[bucket], dtype=np.float64)
                    used_bucket = bucket
                    break
            
            # Fall back to first available bucket if none of the preferred ones exist
            if matrix is None:
                first_bucket = next(iter(traffic_matrices.keys()))
                matrix = np.array(traffic_matrices[first_bucket], dtype=np.float64)
                used_bucket = first_bucket
            
            file_num_ranks = matrix.shape[0]
            file_num_experts = matrix.shape[1]
            
            # Handle size mismatches
            if file_num_experts != self.num_experts:
                print(f"Warning: Distribution file has {file_num_experts} experts, "
                      f"but model has {self.num_experts}. Will tile/truncate.")
                # Tile or truncate to match num_experts
                if file_num_experts < self.num_experts:
                    # Tile columns to match
                    repeats = (self.num_experts + file_num_experts - 1) // file_num_experts
                    matrix = np.tile(matrix, (1, repeats))[:, :self.num_experts]
                else:
                    # Truncate columns
                    matrix = matrix[:, :self.num_experts]
            
            self.external_matrix = matrix
            print(f"Loaded distribution from {filepath} (bucket: {used_bucket}): {file_num_ranks} ranks x {file_num_experts} experts")
            
        except Exception as e:
            print(f"Error loading distribution file {filepath}: {e}")
            print("Falling back to uniform distribution")
            self.token_distribution = "uniform"
            self.external_matrix = None
    
    def _load_ep_routes(self, filepath: str) -> None:
        """Load pre-computed EP routes from JSON file.
        
        The file format (generated by compute_ep_routes.py with --top-k):
        {
            "routes": {
                "0": {
                    "1": [
                        {"path": [0, 1], "hops": 1, "weight": 0.26},
                        {"path": [0, 2, 1], "hops": 2, "weight": 0.13},
                        ...
                    ],
                    ...
                },
                ...
            },
            "metadata": {"top_k": 8, "weight_formula": "1/hops, normalized per pair", ...}
        }
        
        Args:
            filepath: Path to routes JSON file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Convert string keys to int (JSON only supports string keys)
            self.ep_routes = {}
            for src_str, dst_dict in data["routes"].items():
                src = int(src_str)
                self.ep_routes[src] = {}
                for dst_str, routes_list in dst_dict.items():
                    dst = int(dst_str)
                    # Each routes_list is a list of {path, hops, weight}
                    self.ep_routes[src][dst] = routes_list
            
            meta = data.get("metadata", {})
            print(f"Loaded EP routes from {filepath}: {meta.get('node_count', '?')} nodes")
            print(f"  Direct: {meta.get('direct_routes', '?')}, Multi-hop: {meta.get('multi_hop_routes', '?')}")
            print(f"  Top-k: {meta.get('top_k', 1)}, Weight formula: {meta.get('weight_formula', 'N/A')}")
            
        except Exception as e:
            print(f"Error loading EP routes {filepath}: {e}")
            print("Falling back to direct routing")
            self.ep_routes = None
    
    def _get_ep_routes(self, src_local: int, dst_local: int) -> List[Dict]:
        """Get all routes from src to dst with their weights.
        
        Args:
            src_local: Source node index (0-based within EP group)
            dst_local: Destination node index (0-based within EP group)
            
        Returns:
            List of route dicts, each with "path" (List[int]) and "weight" (float)
            e.g., [{"path": [0, 1], "weight": 0.26}, {"path": [0, 2, 1], "weight": 0.13}, ...]
        """
        if self.ep_routes is None:
            # Direct route fallback
            return [{"path": [src_local, dst_local], "weight": 1.0}]
        
        routes = self.ep_routes.get(src_local, {}).get(dst_local, None)
        if routes is None:
            return [{"path": [src_local, dst_local], "weight": 1.0}]
        return routes
    
    def _compute_ep_routing(self, ep_group: List[int], ep_comm_size: int, layer_seed: int) -> Dict[int, Dict[int, int]]:
        """Pre-compute routing for EP P2P communication.
        
        Uses a two-step algorithm:
        1. Token → Expert: Distribute tokens to experts using distribution (uniform/file)
        2. Expert → GPU: Coalesce tokens to GPUs based on fixed expert→GPU mapping
        
        For "file" mode: shuffles which distribution column maps to which expert per layer.
        Both modes use multinomial sampling for realistic random variance.
        
        Args:
            ep_group: List of GPU IDs in the EP group
            ep_comm_size: Total communication size (bytes) - the total data each GPU dispatches
            layer_seed: Seed for reproducible random routing per layer
            
        Returns:
            Dict[src_gpu][dst_gpu] -> bytes to send from src to dst (includes local for bookkeeping)
        """
        rng = np.random.default_rng(layer_seed)
        routing = {}
        
        sorted_ep_group = sorted(ep_group)
        num_gpus = len(ep_group)
        experts_per_gpu = self.num_experts // num_gpus
        
        # Convert bytes to token count for multinomial sampling
        total_tokens = max(1, int(ep_comm_size / self.bytes_per_val))
        
        # For file mode: create shuffle permutation for distribution columns
        # This determines which distribution pattern each expert uses this layer
        dist_permutation = None
        if self.token_distribution == "file" and self.external_matrix is not None:
            dist_permutation = rng.permutation(self.num_experts)
        
        for src_idx, src_gpu in enumerate(sorted_ep_group):
            if self.token_distribution == "file" and self.external_matrix is not None:
                # File mode: use external distribution with shuffle
                # Get distribution ratios for this source rank
                # Handle case where external matrix has fewer rows than ep_size
                matrix_src_idx = src_idx % self.external_matrix.shape[0]
                original_ratios = self.external_matrix[matrix_src_idx].copy()
                
                # Shuffle: expert i uses distribution value from column dist_permutation[i]
                shuffled_ratios = original_ratios[dist_permutation]
                
                # Normalize to probabilities
                probs = shuffled_ratios / shuffled_ratios.sum()
            else:
                # Uniform mode: use Dirichlet with configurable alpha
                # High alpha = near-uniform, low alpha = high variance
                probs = rng.dirichlet([self.token_distribution_alpha] * self.num_experts)
            
            # Random sample tokens to each expert using multinomial
            expert_tokens = rng.multinomial(total_tokens, probs)
            
            # Coalesce experts → GPUs (FIXED mapping: experts 0 to experts_per_gpu-1 → GPU 0, etc.)
            gpu_tokens = []
            for dst_gpu_idx in range(num_gpus):
                start_expert = dst_gpu_idx * experts_per_gpu
                end_expert = start_expert + experts_per_gpu
                gpu_tokens.append(int(np.sum(expert_tokens[start_expert:end_expert])))
            
            # Convert back to bytes
            sizes = [tokens * self.bytes_per_val for tokens in gpu_tokens]
            
            # Handle rounding: add remainder to first bucket to ensure exact total
            remainder = ep_comm_size - sum(sizes)
            if remainder > 0 and sizes:
                sizes[0] += remainder
            
            routing[src_gpu] = {
                dst_gpu: sizes[i]
                for i, dst_gpu in enumerate(sorted_ep_group)
            }
        
        return routing
    
    def _generate_ep_p2p(self, npu_id: int, ep_group: List[int], 
                          send_parents: Optional[List[ChakraNode]], 
                          recv_parents: Optional[List[ChakraNode]],
                          name_prefix: str,
                          routing: Dict[int, Dict[int, int]],
                          invert: bool = False) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate P2P sends and receives for EP communication.
        
        Supports both direct routing and expander-based multi-hop routing.
        For expander topology, routes through intermediate GPUs when not directly connected.
        
        Args:
            npu_id: Current GPU ID
            ep_group: List of GPU IDs in the EP group
            send_parents: Parent nodes for send operations
            recv_parents: Parent nodes for receive operations
            name_prefix: Prefix for node names
            routing: Pre-computed routing from _compute_ep_routing
                     routing[src][dst] = bytes from src to dst
            invert: If True, invert the routing (for combine phase)
            
        Returns:
            Tuple of (all_nodes, send_nodes, recv_nodes)
        """
        all_nodes = []
        send_nodes = []
        recv_nodes = []
        
        sorted_ep_group = sorted(ep_group)
        gpu_to_local = {gpu: idx for idx, gpu in enumerate(sorted_ep_group)}
        local_to_gpu = {idx: gpu for idx, gpu in enumerate(sorted_ep_group)}
        npu_local = gpu_to_local[npu_id]
        
        # Check if using multi-hop routing
        use_multi_hop = (self.ep_routing == "multi_hop" and self.ep_routes is not None)
        
        if use_multi_hop:
            return self._generate_ep_p2p_multi_hop(
                npu_id, ep_group, send_parents, recv_parents, 
                name_prefix, routing, invert,
                gpu_to_local, local_to_gpu, npu_local)
        
        # Direct routing (original implementation)
        if invert:
            # Combine phase: invert the routing
            for dst_gpu in sorted_ep_group:
                if dst_gpu != npu_id:
                    size = routing.get(dst_gpu, {}).get(npu_id, 0)
                    if size > 0:
                        snd = send(npu_id, dst_gpu, size, 
                                  name=f"{name_prefix}_send_to_{dst_gpu}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
            
            for src_gpu in sorted_ep_group:
                if src_gpu != npu_id:
                    size = routing.get(npu_id, {}).get(src_gpu, 0)
                    if size > 0:
                        rcv = receive(src_gpu, npu_id, size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
        else:
            # Dispatch phase: normal routing
            for dst_gpu in sorted_ep_group:
                if dst_gpu != npu_id:
                    size = routing.get(npu_id, {}).get(dst_gpu, 0)
                    if size > 0:
                        snd = send(npu_id, dst_gpu, size, 
                                  name=f"{name_prefix}_send_to_{dst_gpu}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
            
            for src_gpu in sorted_ep_group:
                if src_gpu != npu_id:
                    size = routing.get(src_gpu, {}).get(npu_id, 0)
                    if size > 0:
                        rcv = receive(src_gpu, npu_id, size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
        
        return all_nodes, send_nodes, recv_nodes
    
    def _generate_ep_p2p_multi_hop(self, npu_id: int, ep_group: List[int],
                                    send_parents: Optional[List[ChakraNode]],
                                    recv_parents: Optional[List[ChakraNode]],
                                    name_prefix: str,
                                    routing: Dict[int, Dict[int, int]],
                                    invert: bool,
                                    gpu_to_local: Dict[int, int],
                                    local_to_gpu: Dict[int, int],
                                    npu_local: int) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate P2P nodes with multi-hop routing (e.g., expander topology).
        
        For each data flow (src → dst), splits the traffic across multiple
        weighted routes. Each route gets a portion of the data based on its weight.
        
        Dependency structure for A→B with routes [A→C→B (50%), A→D→B (50%)]:
        - send_parents → A sends to C (50%)
        - send_parents → A sends to D (50%)
        - C recv from A → C sends to B
        - D recv from A → D sends to B
        - B recv from C ─┬→ (returned in recv_nodes for next node to depend on)
        - B recv from D ─┘
        
        This GPU may participate in a flow as:
        - Source: send to first hop (depends on send_parents)
        - Destination: receive from last hop (returned in recv_nodes)
        - Intermediate: receive from prev hop → send to next hop (forwarding chain)
        """
        all_nodes = []
        send_nodes = []  # Sends originating from this GPU (not forwards)
        recv_nodes = []  # Recvs destined for this GPU (not forwards) - for next node dependency
        
        sorted_ep_group = sorted(ep_group)
        
        # Process all data flows
        for src_gpu in sorted_ep_group:
            for dst_gpu in sorted_ep_group:
                if src_gpu == dst_gpu:
                    continue
                
                # Get total size for this flow (considering invert for combine phase)
                if invert:
                    # Combine: src sends back to dst what dst originally sent
                    total_size = routing.get(dst_gpu, {}).get(src_gpu, 0)
                else:
                    # Dispatch: src sends to dst
                    total_size = routing.get(src_gpu, {}).get(dst_gpu, 0)
                
                if total_size <= 0:
                    continue
                
                src_local = gpu_to_local[src_gpu]
                dst_local = gpu_to_local[dst_gpu]
                
                # Get all pre-computed routes with their weights
                routes = self._get_ep_routes(src_local, dst_local)
                
                # Process each route, splitting traffic by weight
                for route_idx, route_info in enumerate(routes):
                    route = route_info["path"]
                    weight = route_info["weight"]
                    
                    # Split size by weight
                    route_size = int(total_size * weight)
                    if route_size <= 0:
                        continue
                    
                    # Find this GPU's position in the route
                    try:
                        my_pos = route.index(npu_local)
                    except ValueError:
                        # This GPU is not in this route
                        continue
                    
                    is_source = (my_pos == 0)
                    is_dest = (my_pos == len(route) - 1)
                    is_intermediate = not is_source and not is_dest
                    
                    # Route suffix for naming (to distinguish multiple routes)
                    route_suffix = f"_r{route_idx}" if len(routes) > 1 else ""
                    
                    if is_source:
                        # Send to first hop (next in route)
                        next_local = route[1]
                        next_gpu = local_to_gpu[next_local]
                        
                        hop_suffix = "" if len(route) == 2 else f"_via_{next_gpu}"
                        snd = send(npu_id, next_gpu, route_size,
                                  name=f"{name_prefix}_send_to_{dst_gpu}{hop_suffix}{route_suffix}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
                        
                    elif is_dest:
                        # Receive from last hop (prev in route)
                        prev_local = route[-2]
                        prev_gpu = local_to_gpu[prev_local]
                        
                        hop_suffix = "" if len(route) == 2 else f"_via_{prev_gpu}"
                        rcv = receive(prev_gpu, npu_id, route_size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}{hop_suffix}{route_suffix}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
                        
                    elif is_intermediate:
                        # Forwarding: receive from prev hop, send to next hop
                        prev_local = route[my_pos - 1]
                        next_local = route[my_pos + 1]
                        prev_gpu = local_to_gpu[prev_local]
                        next_gpu = local_to_gpu[next_local]
                        
                        # Receive from previous hop
                        fwd_rcv = receive(prev_gpu, npu_id, route_size,
                                         name=f"{name_prefix}_fwd_recv_{src_gpu}_to_{dst_gpu}{route_suffix}",
                                         parents=recv_parents,
                                         is_ep_comm=True)
                        all_nodes.append(fwd_rcv)
                        
                        # Send to next hop (depends on receiving first - the key dependency!)
                        fwd_snd = send(npu_id, next_gpu, route_size,
                                      name=f"{name_prefix}_fwd_send_{src_gpu}_to_{dst_gpu}{route_suffix}",
                                      parents=[fwd_rcv],
                                      is_ep_comm=True)
                        all_nodes.append(fwd_snd)
        
        return all_nodes, send_nodes, recv_nodes

    def fwd(self, name="node_fwd", pg_name=None, num_batches=1, 
            npu_id: int = None, ep_group: List[int] = None, layer: int = 0) -> list[ChakraNode]:
        """Forward pass for MoE Transformer layer.
        
        Flow:
        1. Attention (with GQA) -> TP AllReduce
        2. Router/Gating
        3. [If EP > 1] EP All-to-All or P2P Dispatch
        4. Routed Expert FFN
        5. [If shared experts] Shared Expert FFN (parallel, no EP comm)
        6. [If EP > 1] EP All-to-All or P2P Combine
        
        Args:
            name: Name prefix for generated nodes
            pg_name: Process group name for collective operations
            num_batches: Number of batches to process
            npu_id: GPU ID (required for P2P EP communication)
            ep_group: List of GPU IDs in the EP group (required for P2P EP communication)
            layer: Layer index within the model (used for unique random routing per layer)
        """
        # Validate P2P requirements
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            if npu_id is None or ep_group is None:
                raise ValueError("npu_id and ep_group are required for P2P EP communication")
        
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
        # 4. EP DISPATCH (tokens -> experts)
        # ------------------------------------------------------------------
        ep_dispatch_nodes = []
        ep_dispatch_recv_nodes = []  # Track recv nodes separately for dependencies
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            
            if self.ep_comm_type == "p2p":
                # P2P mode: compute routing and generate send/recv nodes
                # Use layer index in seed for unique random routing per layer
                # Combine name hash (microbatch) + layer index for full uniqueness
                layer_seed = (hash(name) ^ (layer * 31337)) & 0xFFFFFFFF
                routing = self._compute_ep_routing(ep_group, ep_comm_size, layer_seed)
                
                # Dispatch: both sends and recvs depend on gating_compute
                ep_dispatch_nodes, _, ep_dispatch_recv_nodes = self._generate_ep_p2p(
                    npu_id, ep_group, 
                    send_parents=[gating_compute], 
                    recv_parents=[gating_compute],
                    name_prefix=f"{name}_ep_dispatch", 
                    routing=routing)
            else:
                # AllToAll mode (default)
                ep_dispatch_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[gating_compute], name=f"{name}_ep_a2a_dispatch")
                ep_dispatch_nodes = [ep_dispatch_last]
                ep_dispatch_recv_nodes = [ep_dispatch_last]
        
        # ------------------------------------------------------------------
        # 5. Routed Expert FFN compute
        # Each token activates num_experts_per_tok experts
        # With EP, experts are distributed, so each GPU computes ~(top_k / EP) per token
        # Depends on ALL dispatch recv nodes (must receive all tokens before computing)
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        if self.ep_size > 1:
            routed_expert_flops = routed_expert_flops // self.ep_size
        # Routed expert depends on ALL dispatch recv nodes
        routed_expert_parents = ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute]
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
        # 7. EP COMBINE (results -> original ranks)
        # NOTE: Experts are NOT tensor-parallel, so no TP AllReduce here!
        # Combine sends depend on routed_expert_compute
        # Combine recvs depend on ALL dispatch recv nodes (same as routed_expert)
        # ------------------------------------------------------------------
        ep_combine_nodes = []
        ep_combine_send_nodes = []
        ep_combine_recv_nodes = []
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            
            if self.ep_comm_type == "p2p":
                # P2P mode: generate individual send/recv nodes
                # Combine is INVERSE of dispatch:
                # - Sends go to GPUs that sent to us in dispatch (return their processed tokens)
                # - Recvs come from GPUs we sent to in dispatch (get our tokens back)
                # Sends depend on routed_expert_compute (we computed, now send results)
                # Recvs depend on ALL dispatch recv nodes (can start receiving once dispatch done)
                ep_combine_nodes, ep_combine_send_nodes, ep_combine_recv_nodes = self._generate_ep_p2p(
                    npu_id, ep_group, 
                    send_parents=[routed_expert_compute], 
                    recv_parents=ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute],
                    name_prefix=f"{name}_ep_combine",
                    routing=routing,
                    invert=True)  # Combine uses inverted routing
            else:
                # AllToAll mode (default)
                ep_combine_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_combine")
                ep_combine_nodes = [ep_combine_last]
                ep_combine_recv_nodes = [ep_combine_last]

        # Assemble node list in dependency order
        nodes = [attention_compute]
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(gating_compute)
        # Add EP dispatch nodes
        nodes.extend(ep_dispatch_nodes)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        # Add EP combine nodes
        nodes.extend(ep_combine_nodes)
        
        # Track last compute nodes for inter-batch overlap
        # (next batch can start compute while this batch's combine comm is in progress)
        last_compute_nodes = [routed_expert_compute]
        if shared_expert_compute is not None:
            last_compute_nodes.append(shared_expert_compute)
        
        # Add sync node that depends on ALL combine send AND recv nodes
        # This ensures the next layer (within same batch) depends on all communication completing
        if self.ep_comm_type == "p2p" and (ep_combine_send_nodes or ep_combine_recv_nodes):
            sync_parents = ep_combine_send_nodes + ep_combine_recv_nodes
            # flops=1, tensor_size=1 to ensure non-zero runtime and proper completion
            sync_node = compute(1, 1, parents=sync_parents, name=f"{name}_ep_combine_sync")
            nodes.append(sync_node)

        return nodes, last_compute_nodes


    def bckwd(self, name="node_bckwd", pg_name=None, num_batches=1,
              npu_id: int = None, ep_group: List[int] = None, layer: int = 0) -> list[ChakraNode]:
        """Backward pass for MoE Transformer layer.
        
        Flow (reverse of forward):
        1. [If EP > 1] EP grad through combine (P2P or A2A)
        2. Routed Expert FFN backward
        3. [If shared experts] Shared Expert FFN backward
        4. [If EP > 1] EP grad through dispatch (P2P or A2A)
        5. Router/Gating backward
        6. TP AllReduce for attention gradient
        7. Attention backward
        
        Args:
            name: Name prefix for generated nodes
            pg_name: Process group name for collective operations
            num_batches: Number of batches to process
            npu_id: GPU ID (required for P2P EP communication)
            ep_group: List of GPU IDs in the EP group (required for P2P EP communication)
            layer: Layer index within the model (used for unique random routing per layer)
        """
        # Validate P2P requirements
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            if npu_id is None or ep_group is None:
                raise ValueError("npu_id and ep_group are required for P2P EP communication")
        
        # Tensor sizes
        weight_size = int(12 * self.hidden_size * self.hidden_size * self.bytes_per_val * self.scale)
        activation_size = int(num_batches * self.sequence_len * self.hidden_size * self.bytes_per_val * self.scale)
        tensor_size = weight_size + activation_size
        
        tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
        ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)

        # Pre-compute routing for backward (use same seed pattern as forward)
        # Use layer index in seed for unique random routing per layer
        routing = None
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            layer_seed = (hash(name) ^ (layer * 31337)) & 0xFFFFFFFF
            routing = self._compute_ep_routing(ep_group, ep_comm_size, layer_seed)
        
        # ------------------------------------------------------------------
        # 0. Create backward start sync node for P2P EP
        # This node has no parents initially - orchestrator will add dependencies.
        # All EP P2P nodes will depend on this, ensuring proper scheduling.
        # ------------------------------------------------------------------
        backward_start_node = None
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            # flops=1, tensor_size=1 to ensure non-zero runtime and proper completion
            backward_start_node = compute(1, 1, parents=None, name=f"{name}_backward_start")
        
        # ------------------------------------------------------------------
        # 1. EP backward through combine (grad flows back to experts)
        # Gradient flow is reverse of forward combine, so same pattern as forward dispatch
        # P2P nodes depend on backward_start_node (orchestrator sets dependencies there)
        # ------------------------------------------------------------------
        ep_grad_combine_nodes = []
        ep_grad_combine_recv_nodes = []
        if self.ep_size > 1:
            if self.ep_comm_type == "p2p":
                ep_grad_combine_nodes, _, ep_grad_combine_recv_nodes = self._generate_ep_p2p(
                    npu_id, ep_group, 
                    send_parents=[backward_start_node],
                    recv_parents=[backward_start_node],
                    name_prefix=f"{name}_ep_grad_combine",
                    routing=routing,
                    invert=False)  # Same pattern as forward dispatch
            else:
                ep_grad_combine_last = alltoall(ep_comm_size, pg_name=pg_name, name=f"{name}_ep_a2a_grad_combine")
                ep_grad_combine_nodes = [ep_grad_combine_last]
                ep_grad_combine_recv_nodes = [ep_grad_combine_last]

        # ------------------------------------------------------------------
        # 2. Routed Expert FFN backward (2x forward FLOPs for gradient computation)
        # With EP, experts are distributed, so each GPU computes ~(top_k / EP) per token
        # Depends on ALL grad_combine recv nodes
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        if self.ep_size > 1:
            routed_expert_flops = routed_expert_flops // self.ep_size
        # Fall back to backward_start_node if no recv nodes (routing sent nothing to this GPU)
        routed_grad_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
        routed_expert_compute = compute(2 * routed_expert_flops, tensor_size, parents=routed_grad_parents, name=f"{name}_routed_expert_compute")

        # ------------------------------------------------------------------
        # 3. Shared Expert FFN backward (2x forward FLOPs)
        # Depends on ALL grad_combine recv nodes (same as routed)
        # ------------------------------------------------------------------
        shared_expert_compute = None
        if self.num_shared_experts > 0:
            shared_expert_flops = self._compute_expert_flops(num_batches, self.num_shared_experts)
            if self.tp_size > 1:
                shared_expert_flops = shared_expert_flops // self.tp_size
                
            # Shared experts backward runs in parallel with routed backward
            # Fall back to backward_start_node if no recv nodes
            shared_grad_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
            shared_expert_compute = compute(2 * shared_expert_flops, tensor_size, parents=shared_grad_parents, name=f"{name}_shared_expert_compute")

        # ------------------------------------------------------------------
        # 4. EP backward through dispatch (grad flows back to original ranks)
        # Gradient flow is reverse of forward dispatch, so same pattern as forward combine
        # Sends depend on routed_expert_compute
        # Recvs depend on ALL grad_combine recv nodes
        # ------------------------------------------------------------------
        ep_grad_dispatch_nodes = []
        ep_grad_dispatch_recv_nodes = []
        if self.ep_size > 1:
            if self.ep_comm_type == "p2p":
                # Fall back to backward_start_node if no recv nodes
                dispatch_recv_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
                ep_grad_dispatch_nodes, _, ep_grad_dispatch_recv_nodes = self._generate_ep_p2p(
                    npu_id, ep_group, 
                    send_parents=[routed_expert_compute],
                    recv_parents=dispatch_recv_parents,
                    name_prefix=f"{name}_ep_grad_dispatch",
                    routing=routing,
                    invert=True)  # Same pattern as forward combine (inverted from dispatch)
            else:
                ep_grad_dispatch_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_grad_dispatch")
                ep_grad_dispatch_nodes = [ep_grad_dispatch_last]
                ep_grad_dispatch_recv_nodes = [ep_grad_dispatch_last]

        # ------------------------------------------------------------------
        # 5. Router/Gating backward (2x forward FLOPs)
        # Gating grad must wait for both routed and shared expert gradients.
        # ------------------------------------------------------------------
        gating_flops = self._compute_router_flops(num_batches)
        if ep_grad_dispatch_recv_nodes:
            # EP case: wait for ALL dispatch recv nodes and shared experts if present
            gating_grad_parents = list(ep_grad_dispatch_recv_nodes)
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
        # Add backward start sync node first (for P2P EP)
        # This is the node the orchestrator adds dependencies to
        if backward_start_node is not None:
            nodes.append(backward_start_node)
        # Add EP grad combine nodes
        nodes.extend(ep_grad_combine_nodes)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        # Add EP grad dispatch nodes
        nodes.extend(ep_grad_dispatch_nodes)
        nodes.append(gating_grad_compute)
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(attention_compute)

        # For backward, last compute is attention_compute (end of backward pass)
        last_compute_nodes = [attention_compute]

        return nodes, last_compute_nodes
