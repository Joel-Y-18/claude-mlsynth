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

import json
import os
import sys
from pathlib import Path
import argparse

# Ensure local imports work without modifying system-wide settings
#PROJECT_ROOT = Path(__file__).resolve().parents[1]
#sys.path.insert(0, str(PROJECT_ROOT))

from Wrapper.ComputeWrapper import ComputeWrapper
from Orchestrator.MegatronLM import MegatronLM
from Model.Transformer import Transformer
from Model.TransformerMoe import TransformerMoe
from chakra.src.third_party.utils.protolib import encodeMessage as encode_message
import yaml


def write_comm_groups(comm_groups, path=""):
    with open(path + "comm_groups.json", "w") as f:
        json.dump(comm_groups, f, indent=2, sort_keys=True)

def write_nodes(nodes, name, path=""):
    for npu_id in nodes.keys():
        with open(path + f"{name}.{npu_id}.et", "wb") as et:
            for node in nodes[npu_id]:
                encode_message(et, node)

def validate_config(cfg):
    if cfg["model"]["batch_size"] < cfg["parallelism"]["dp_size"]:
        raise ValueError(f"num batches (batch_size={cfg['model']['batch_size']}) must be greater than num dp groups (dp_size={cfg['parallelism']['dp_size']})!")
    batch_size = cfg["model"]["batch_size"] // cfg["parallelism"]["dp_size"]

    if batch_size < cfg["model"]["num_microbatches"]:
        raise ValueError(f"num batches (batch_size={cfg['model']['batch_size']}) must be greater than num microbatches (num_microbatches={cfg['model']['num_microbatches']})!")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize workload from YAML config")
    parser.add_argument("-c", "--config", default="input.yaml", help="Path to input YAML config file")
    args = parser.parse_args(argv)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    validate_config(cfg)

    model_cfg = cfg["model"]
    par = cfg["parallelism"]
    
    # Detect MoE model
    is_moe = (
        cfg.get("workload", {}).get("trace_type") == "moe" or
        "moe" in model_cfg or
        par.get("ep", 1) > 1
    )
    
    # Include EP in name for MoE models
    if is_moe:
        ep_size = par.get("ep", 1)
        name = f"{model_cfg['name']}_{par['dp_size']}dp_{par['pp_size']}pp_{par['tp_size']}tp_{ep_size}ep_{model_cfg['batch_size']}B_{model_cfg['sequence_len']}S_{model_cfg['vocab_size']}V_{model_cfg['hidden_size']}d_{model_cfg['bytes_per_val']}b_{int(model_cfg['scale']*100)}scale"
    else:
        name = f"{model_cfg['name']}_{par['dp_size']}dp_{par['pp_size']}pp_{par['tp_size']}tp_{model_cfg['batch_size']}B_{model_cfg['sequence_len']}S_{model_cfg['vocab_size']}V_{model_cfg['hidden_size']}d_{model_cfg['bytes_per_val']}b_{int(model_cfg['scale']*100)}scale"
    
    os.makedirs(f"output", exist_ok=True)
    # make name directory
    os.makedirs(f"output/{name}", exist_ok=True)
    os.makedirs(f"output/{name}/et", exist_ok=True)

    # Create appropriate model type
    if is_moe:
        ep_size = par.get("ep", 1)
        
        # Parse MoE-specific config
        moe_cfg = model_cfg.get("moe", {})
        attn_cfg = model_cfg.get("attention", {})
        
        # Extract MoE parameters with defaults
        num_experts = moe_cfg.get("num_experts", 64)
        num_experts_per_tok = moe_cfg.get("num_experts_per_tok", moe_cfg.get("top_k", 8))
        num_shared_experts = moe_cfg.get("num_shared_experts", 0)
        moe_intermediate_size = moe_cfg.get("moe_intermediate_size", None)
        capacity_factor = moe_cfg.get("capacity_factor", 1.25)
        ep_comm_type = moe_cfg.get("ep_comm_type", "alltoall")  # "alltoall" or "p2p"
        
        # Extract token distribution parameters
        token_distribution = moe_cfg.get("token_distribution", "uniform")  # "uniform" or "file"
        token_distribution_file = moe_cfg.get("token_distribution_file", None)
        token_distribution_alpha = moe_cfg.get("token_distribution_alpha", 100.0)
        
        # Extract EP routing parameters
        ep_routing = moe_cfg.get("ep_routing", "direct")  # "direct" or "multi_hop"
        ep_routes_file = moe_cfg.get("ep_routes_file", None)  # Pre-computed routes for multi-hop
        
        # Extract attention parameters for GQA
        num_attention_heads = attn_cfg.get("num_attention_heads", None)
        num_kv_heads = attn_cfg.get("num_kv_heads", None)
        
        model = TransformerMoe(
            num_layers=model_cfg["num_layers"],
            hidden_size=model_cfg["hidden_size"],
            sequence_len=model_cfg["sequence_len"],
            vocab_size=model_cfg["vocab_size"],
            batch_size=model_cfg["batch_size"],
            bytes_per_val=model_cfg["bytes_per_val"],
            ep_size=ep_size,
            tp_size=par["tp_size"],
            # MoE parameters
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            moe_intermediate_size=moe_intermediate_size,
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
            scale=model_cfg.get("scale", 1),
            name=model_cfg["name"]
        )
        
        # Print MoE configuration summary
        print(f"Creating MoE model:")
        print(f"  - ep_size={ep_size}, tp_size={par['tp_size']}, ep_comm_type={ep_comm_type}")
        print(f"  - num_experts={num_experts}, num_experts_per_tok={num_experts_per_tok}")
        print(f"  - num_shared_experts={num_shared_experts}")
        print(f"  - moe_intermediate_size={moe_intermediate_size or '4*hidden_size (default)'}")
        if token_distribution == "file":
            print(f"  - token_distribution=file ({token_distribution_file})")
        else:
            print(f"  - token_distribution=uniform (alpha={token_distribution_alpha})")
        print(f"  - ep_routing={ep_routing}")
        if ep_routing == "multi_hop":
            print(f"    routes_file={ep_routes_file}")
        if num_kv_heads:
            print(f"  - GQA: num_attention_heads={num_attention_heads}, num_kv_heads={num_kv_heads}")
    else:
        model = Transformer(cfg)
    
    if "wrapper" in cfg:
        model = ComputeWrapper(model, cfg)
    
    # Normalize ep -> ep_size for orchestrator compatibility
    if "ep" in par and "ep_size" not in par:
        par["ep_size"] = par["ep"]
    
    orchestrator = MegatronLM(model, cfg)

    comm_groups = orchestrator.generate_comm_groups()
    write_comm_groups(comm_groups, path=f"output/{name}/")

    nodes = orchestrator.exec()
    write_nodes(nodes, name, path=f"output/{name}/et/")
    
    print(f"\nOutput written to: output/{name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
