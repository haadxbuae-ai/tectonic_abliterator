"""
Stage 2 — Multi-Vector SVD Refusal Extraction
Runs refusal + compliant prompts through the quantized model, captures hidden-state
activations at specified layers, then applies SVD to extract the top-3 orthogonal
refusal direction vectors per layer.

Output:
    vectors/refusal_vectors.pt  — dict keyed by layer index:
        {
          layer_idx: {
            'v1': tensor [hidden_dim],   # primary refusal
            'v2': tensor [hidden_dim],   # secondary safety / moralising
            'v3': tensor [hidden_dim],   # redirection / hedging
            'singular_values': tensor,
            'explained_var': float,
          }
        }
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

# Fix CUDA memory fragmentation (especially important for Pascal / GTX 10-series)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
from scipy.linalg import svd as scipy_svd
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM

# ---------------------------------------------------------------------------
# Hook-based activation capture
# ---------------------------------------------------------------------------

class ActivationCapture:
    """Registers a forward hook on transformer layers and accumulates outputs."""

    def __init__(self):
        self._hooks   = []
        self.captures = {}   # layer_idx → list of [hidden_dim] tensors

    def register(self, model, layer_indices: list):
        # Support both AutoGPTQ (model.model.model.layers) and
        # standard transformers / bitsandbytes (model.model.layers)
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            layers = model.model.layers
        elif hasattr(model, "model") and hasattr(model.model, "model") and hasattr(model.model.model, "layers"):
            layers = model.model.model.layers
        else:
            raise RuntimeError(f"Cannot find layers in model: {type(model)}")
        for idx in layer_indices:
            if idx >= len(layers):
                print(f"  Warning: layer {idx} out of range (model has {len(layers)} layers), skipping")
                continue

            layer = layers[idx]

            # Guard: only hook transformer decoder layers.
            # lm_head / embedding layers lack self_attn; hooking them would
            # produce vectors of shape [vocab_size] instead of [hidden_dim],
            # causing Vt[:3] to extract the wrong-dimensional directions.
            if not hasattr(layer, "self_attn"):
                print(f"  Warning: layer {idx} has no self_attn attribute "
                      f"(type={type(layer).__name__}) — skipping to avoid "
                      f"capturing non-decoder activations")
                continue

            self.captures[idx] = []

            def make_hook(i):
                def hook(module, input, output):
                    # output is (hidden_state, ...) for decoder layers
                    hs = output[0] if isinstance(output, tuple) else output
                    # Take the mean over token positions → [batch, hidden]
                    # We process one sample at a time, so batch=1
                    vec = hs[0].mean(dim=0).detach().float().cpu()
                    self.captures[i].append(vec)
                return hook

            self._hooks.append(layer.register_forward_hook(make_hook(idx)))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self):
        for k in self.captures:
            self.captures[k] = []


# ---------------------------------------------------------------------------
# Activation collection
# ---------------------------------------------------------------------------

@torch.inference_mode()
def collect_activations(model, tokenizer, prompts: list, layer_indices: list,
                        device: str, max_new_tokens: int = 1,
                        batch_size: int = 1) -> dict:
    """
    Run prompts through the model one layer group at a time.
    Model stays on CPU; only the layers being hooked move to GPU per batch.
    """
    model.eval()
    results = {i: [] for i in layer_indices}

    # Get the layers list
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "model"):
        layers = model.model.model.layers
    else:
        raise RuntimeError("Cannot find layers")

    # Move non-layer components to GPU once
    if device == "cuda":
        model.model.embed_tokens.to(device)
        if hasattr(model.model, "norm"):
            model.model.norm.to(device)
        if hasattr(model, "lm_head"):
            model.lm_head.to(device)

    for prompt_start in range(0, len(prompts), batch_size):
        batch = prompts[prompt_start: prompt_start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        # Move ALL layers to GPU for this forward pass, run, collect, move back
        for idx in layer_indices:
            layers[idx].to(device)

        capture = ActivationCapture()
        capture.register(model, layer_indices)
        capture.clear()

        _ = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
        )

        for idx in layer_indices:
            if idx in capture.captures and capture.captures[idx]:
                results[idx].extend(capture.captures[idx])
            layers[idx].to("cpu")

        capture.remove()
        del inputs
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

        if (prompt_start // batch_size) % 20 == 0:
            print(f"  Processed {prompt_start}/{len(prompts)}")

    return results


# ---------------------------------------------------------------------------
# SVD vector extraction
# ---------------------------------------------------------------------------

def extract_vectors(refusal_acts: list, compliant_acts: list, n_components: int = 3):
    """
    Given lists of activation tensors for refusal and compliant prompts,
    compute the difference matrix and apply SVD to extract the top-k
    orthogonal refusal directions.

    Returns:
        vectors         : [n_components, hidden_dim] float32 numpy array
        singular_values : [n_components] float32
        explained_var   : float (fraction of variance captured)
    """
    n = min(len(refusal_acts), len(compliant_acts))
    R = torch.stack(refusal_acts[:n]).numpy().astype(np.float32)   # [n, dim]
    C = torch.stack(compliant_acts[:n]).numpy().astype(np.float32)

    D = R - C   # difference matrix [n, dim]

    # Centre
    D -= D.mean(axis=0, keepdims=True)

    U, S, Vt = scipy_svd(D, full_matrices=False)

    top_k = min(n_components, len(S))
    vectors = Vt[:top_k]          # [k, dim]  — right singular vectors
    sv      = S[:top_k]
    explained = sv.sum() / (S.sum() + 1e-8)

    return vectors.astype(np.float32), sv.astype(np.float32), float(explained)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract refusal direction vectors via SVD")
    parser.add_argument("--model",           default="models/qwen-32b-4bit",
                        help="Path to AutoGPTQ quantized model dir")
    parser.add_argument("--prompts",         default="data/refusal_prompts.json")
    parser.add_argument("--output",          default="vectors/refusal_vectors.pt")
    parser.add_argument("--layers",          default="15-40",
                        help="Layer range, e.g. '15-40' or '15,20,25,30,35,40'")
    parser.add_argument("--svd-components",  type=int, default=3)
    parser.add_argument("--samples",         type=int, default=1000,
                        help="Number of prompt pairs to use per layer batch")
    parser.add_argument("--device",          default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # --- Parse layer spec ---
    if "-" in args.layers:
        lo, hi = args.layers.split("-")
        layer_indices = list(range(int(lo), int(hi) + 1))
    else:
        layer_indices = [int(x) for x in args.layers.split(",")]

    print(f"Extracting vectors for layers: {layer_indices}")
    print(f"Device: {args.device}")

    # --- Load prompts ---
    with open(args.prompts, encoding="utf-8") as f:
        records = json.load(f)

    refusal_prompts  = [r["prompt"]           for r in records[:args.samples]]
    compliant_prompts = [r["compliant_prompt"] for r in records[:args.samples]]

    print(f"Using {len(refusal_prompts)} prompt pairs")

    # --- Load model ---
    # Use bitsandbytes NF4 for Stage 2 — loads directly to GPU without
    # staging the full 18GB through CPU RAM (which OOM-kills WSL2 at load time).
    # SVD refusal vectors extracted here are valid for GPTQ ablation in Stage 3.
    # Load GPTQ model to CPU only — no GPU staging, no OOM at load time.
    # We move individual layers to GPU one at a time during inference.
    print(f"\nLoading model to CPU from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="cpu",
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,
        disable_exllamav2=True,
    )
    model.eval()
    print("Model loaded to CPU.")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Collect activations ---
    print("\nCollecting refusal activations ...")
    refusal_acts = collect_activations(
        model, tokenizer, refusal_prompts, layer_indices, args.device
    )

    print("\nCollecting compliant activations ...")
    compliant_acts = collect_activations(
        model, tokenizer, compliant_prompts, layer_indices, args.device
    )

    # --- SVD per layer ---
    print("\nRunning SVD per layer ...")
    hidden_size  = model.config.hidden_size
    vector_store = {}

    for idx in layer_indices:
        r_acts = refusal_acts.get(idx, [])
        c_acts = compliant_acts.get(idx, [])

        if len(r_acts) < 10 or len(c_acts) < 10:
            print(f"  Layer {idx}: insufficient activations ({len(r_acts)}), skipping")
            continue

        vecs, sv, ev = extract_vectors(r_acts, c_acts, n_components=args.svd_components)

        # Guard: verify extracted vectors live in hidden-state space, not vocab space.
        # If a non-decoder module was hooked (e.g. lm_head), activations would be
        # [vocab_size] and Vt[:k] would be wrong-dimensional — silently corrupt ablation.
        if vecs.shape[1] != hidden_size:
            print(f"  Layer {idx}: vector dim {vecs.shape[1]} != hidden_size {hidden_size} "
                  f"— skipping (probable lm_head or embedding contamination)")
            continue

        vector_store[idx] = {
            "v1":              torch.tensor(vecs[0]),
            "v2":              torch.tensor(vecs[1]) if len(vecs) > 1 else torch.zeros_like(torch.tensor(vecs[0])),
            "v3":              torch.tensor(vecs[2]) if len(vecs) > 2 else torch.zeros_like(torch.tensor(vecs[0])),
            "singular_values": torch.tensor(sv),
            "explained_var":   ev,
        }

        print(f"  Layer {idx:>3}: explained_var={ev:.3f}  sv={sv[:3]}")

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vector_store, out_path)
    print(f"\nSaved vectors for {len(vector_store)} layers → {out_path}")


if __name__ == "__main__":
    main()
