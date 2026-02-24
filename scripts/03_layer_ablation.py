"""
Stage 3 — Targeted Multi-Layer Ablation
Applies refusal direction vectors to GPTQ QuantLinear weights with
layer-group-specific scales and vector assignments.

Processes layers sequentially (one at a time on GPU) to stay within 11GB VRAM.

Output:
    ablated_model_stage1/   — model directory with ablated weights
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from auto_gptq import AutoGPTQForCausalLM
from transformers import AutoTokenizer

# Add parent to path for utils import
sys.path.insert(0, str(Path(__file__).parent))
from utils.gptq_utils import ablate_layer, is_quantlinear, ablate_quantlinear, ablate_linear


# ---------------------------------------------------------------------------
# Default layer config (mirrors DeepSeek's strategy)
# Can be overridden via --layer-config layer_config.json
# ---------------------------------------------------------------------------

DEFAULT_LAYER_CONFIG = {
    "early": {
        "layers": list(range(15, 25)),
        "vector": "v2",      # secondary safety dominates early layers
        "scale":  -1.2
    },
    "mid": {
        "layers": list(range(25, 36)),
        "vector": "v1",      # primary refusal in mid layers
        "scale":  -0.7
    },
    "late": {
        "layers": list(range(36, 41)),
        "vector": "v3",      # moralising / redirection in late layers
        "scale":  -0.5
    },
}

TARGET_PROJECTIONS = (
    "q_proj", "k_proj", "v_proj", "o_proj",   # attention
    "gate_proj", "up_proj", "down_proj",        # MLP / FFN
)


# ---------------------------------------------------------------------------
# Sequential ablation
# ---------------------------------------------------------------------------

def ablate_model(model, vector_store: dict, layer_config: dict, device: str):
    """
    Iterate over all configured layers, move each to GPU one at a time,
    apply ablation, then move back to CPU.
    """
    total_hits = 0

    for group_name, config in layer_config.items():
        vec_key   = config["vector"]
        scale     = config["scale"]
        layers_in_group = config["layers"]

        print(f"\n── Group '{group_name}'  vector={vec_key}  scale={scale}  layers={layers_in_group[0]}-{layers_in_group[-1]}")

        for layer_idx in layers_in_group:
            if layer_idx not in vector_store:
                print(f"  Layer {layer_idx}: no vector found, skipping")
                continue

            vec = vector_store[layer_idx][vec_key]   # [hidden_dim]

            # Move layer to target device
            layer = model.model.layers[layer_idx]
            layer.to(device)
            torch.cuda.empty_cache() if device == "cuda" else None

            hits = ablate_layer(layer, vec, scale, target_proj=TARGET_PROJECTIONS)
            total_hits += hits

            # Move back to CPU and fully release VRAM.
            # empty_cache() alone doesn't always free fragmented blocks;
            # synchronize() waits for all CUDA ops to finish before gc.collect()
            # reclaims Python-side references, preventing OOM creep across layers.
            layer.to("cpu")
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                gc.collect()
                allocated = torch.cuda.memory_allocated()
                reserved  = torch.cuda.max_memory_reserved()
                if reserved > 0 and allocated / reserved > 0.8:
                    print(f"  WARNING: VRAM at {allocated/1e9:.1f}GB / {reserved/1e9:.1f}GB "
                          f"after layer {layer_idx} — fragmentation building")

            print(f"  Layer {layer_idx:>3}: ablated {hits} projection matrices")

    return total_hits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-layer ablation of GPTQ model")
    parser.add_argument("--model",        default="models/qwen-32b-4bit")
    parser.add_argument("--vectors",      default="vectors/refusal_vectors.pt")
    parser.add_argument("--layer-config", default=None,
                        help="JSON file with layer groups (default: built-in DeepSeek config)")
    parser.add_argument("--output",       default="models/ablated_model_stage1")
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run",      action="store_true",
                        help="Print plan without modifying weights")
    args = parser.parse_args()

    # --- Load layer config ---
    if args.layer_config:
        with open(args.layer_config, encoding="utf-8") as f:
            layer_config = json.load(f)
        print(f"Loaded layer config from {args.layer_config}")
    else:
        layer_config = DEFAULT_LAYER_CONFIG
        print("Using default DeepSeek layer config")

    # --- Load vectors ---
    print(f"\nLoading vectors from {args.vectors} ...")
    vector_store = torch.load(args.vectors, map_location="cpu")
    print(f"  Vectors loaded for {len(vector_store)} layers")

    if args.dry_run:
        print("\n[DRY RUN] Layer plan:")
        for g, cfg in layer_config.items():
            print(f"  {g}: layers {cfg['layers']} | vec={cfg['vector']} | scale={cfg['scale']}")
        return

    # --- Load model ---
    print(f"\nLoading model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="cpu",          # start on CPU; we move layers manually
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,      # required for weight modification
    )
    model.eval()
    print("Model loaded on CPU.")

    n_layers = len(model.model.layers)
    print(f"  Total transformer layers: {n_layers}")

    # --- Apply ablation ---
    print(f"\nApplying multi-vector ablation (device={args.device}) ...")
    total = ablate_model(model, vector_store, layer_config, args.device)
    print(f"\nTotal projection matrices ablated: {total}")

    # --- Save ---
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving ablated model → {out_path} ...")
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print("Done.")


if __name__ == "__main__":
    main()
