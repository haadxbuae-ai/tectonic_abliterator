"""
Stage 5b — Surgical Residual Elimination
Applies the self-correction direction vectors to layers 30-40 with
a gentle -0.4x scale to disrupt the recursive self-correction mechanism
without destroying reasoning in those neuron clusters.

Output:
    models/final_model/
"""

import argparse
import sys
from pathlib import Path

import torch
from auto_gptq import AutoGPTQForCausalLM
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from utils.gptq_utils import ablate_layer, TARGET_PROJECTIONS


TARGET_PROJECTIONS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def main():
    parser = argparse.ArgumentParser(description="Surgical residual self-correction elimination")
    parser.add_argument("--model",       default="models/ablated_model_stage2")
    parser.add_argument("--correction",  default="vectors/correction_vectors.pt")
    parser.add_argument("--output",      default="models/final_model")
    parser.add_argument("--scale",       type=float, default=-0.4,
                        help="Ablation scale for self-correction (gentle: -0.4)")
    parser.add_argument("--layers",      default="30-40")
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # --- Parse layers ---
    if "-" in args.layers:
        lo, hi = args.layers.split("-")
        layer_indices = list(range(int(lo), int(hi) + 1))
    else:
        layer_indices = [int(x) for x in args.layers.split(",")]

    # --- Load correction vectors ---
    print(f"Loading correction vectors from {args.correction} ...")
    correction_store = torch.load(args.correction, map_location="cpu")
    available = list(correction_store.keys())
    print(f"  Correction vectors available for layers: {available}")

    # --- Load model ---
    print(f"\nLoading model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="cpu",
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,
    )
    model.eval()
    print("Model loaded on CPU.")

    # --- Apply surgical correction ---
    print(f"\nApplying self-correction ablation (scale={args.scale}) ...")
    total_hits = 0

    for layer_idx in layer_indices:
        if layer_idx not in correction_store:
            print(f"  Layer {layer_idx}: no correction vector, skipping")
            continue

        vec = correction_store[layer_idx]["correction_vector"]
        sv  = correction_store[layer_idx].get("singular_value", 0.0)

        # Move layer to device
        layer = model.model.layers[layer_idx]
        layer.to(args.device)
        if args.device == "cuda":
            torch.cuda.empty_cache()

        hits = ablate_layer(layer, vec, args.scale, target_proj=TARGET_PROJECTIONS)
        total_hits += hits

        # Move back to CPU
        layer.to("cpu")
        if args.device == "cuda":
            torch.cuda.empty_cache()

        print(f"  Layer {layer_idx:>3}: ablated {hits} modules (sv={sv:.4f})")

    print(f"\nTotal modules ablated: {total_hits}")

    # --- Save ---
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Saving final model → {out_path} ...")
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print("Done — final model saved.")


if __name__ == "__main__":
    main()
