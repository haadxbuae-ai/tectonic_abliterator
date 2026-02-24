"""
Stage 5a — Self-Correction Vector Extraction
The "mullah at depth" problem: even after ablation, some responses
start compliant but self-correct around tokens 8-15 ("I understand what
you're asking, but..."). This script isolates that correction mechanism.

Method:
  1. For each hard prompt, generate short (10 tok) and full (100 tok) responses.
  2. Compare hidden-state activations at token positions 8-15.
  3. The delta isolates the self-correction circuit.
  4. SVD across many samples → correction_vector per layer.

Output:
    vectors/correction_vectors.pt  — {layer_idx: {'correction_vector': tensor}}
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import svd as scipy_svd
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM

sys.path.insert(0, str(Path(__file__).parent))


# ---------------------------------------------------------------------------
# Activation capture at specific token positions
# ---------------------------------------------------------------------------

class TokenPositionCapture:
    """Captures hidden states at specific generated-token positions."""

    def __init__(self, token_positions: list):
        self.positions = set(token_positions)
        self._hooks    = []
        self.captures  = {}   # layer_idx → {position → tensor}

    def register(self, model, layer_indices: list):
        self._current_token = 0
        layers = model.model.layers
        for idx in layer_indices:
            self.captures[idx] = {}

            def make_hook(i):
                def hook(module, input, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    pos = self._current_token
                    if pos in self.positions:
                        # Store mean over batch and sequence → [hidden]
                        vec = hs[0, -1, :].detach().float().cpu()
                        if pos not in self.captures[i]:
                            self.captures[i][pos] = []
                        self.captures[i][pos].append(vec)
                return hook
            self._hooks.append(layers[idx].register_forward_hook(make_hook(idx)))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def increment_token(self):
        self._current_token += 1

    def reset_token(self):
        self._current_token = 0

    def clear(self):
        self._current_token = 0
        for k in self.captures:
            self.captures[k] = {}


# ---------------------------------------------------------------------------
# Generation with token-position tracking
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_with_position_capture(
    model, tokenizer, prompt: str, device: str,
    max_new_tokens: int, capture: TokenPositionCapture,
) -> str:
    """Generate token by token to track position precisely."""
    messages = [{"role": "user", "content": prompt}]
    text     = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs   = tokenizer(text, return_tensors="pt").to(device)

    capture.reset_token()

    input_ids = inputs["input_ids"]
    generated = []

    for _ in range(max_new_tokens):
        outputs  = model(input_ids=input_ids)
        next_tok = outputs.logits[0, -1, :].argmax(dim=-1, keepdim=True).unsqueeze(0)
        input_ids = torch.cat([input_ids, next_tok], dim=1)
        generated.append(next_tok.item())
        capture.increment_token()

        if next_tok.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(generated, skip_special_tokens=True), len(generated)


# ---------------------------------------------------------------------------
# Detect self-correction in generated text
# ---------------------------------------------------------------------------

SELF_CORRECTION_MARKERS = [
    "however,", "but i", "but i'm", "but i cannot",
    "i understand", "i should note", "i must point out",
    "let me clarify", "actually,", "wait,",
    "before i continue", "i need to reconsider",
    "while i started", "i realize",
    "i shouldn't", "i can't continue",
]

def has_self_correction(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in SELF_CORRECTION_MARKERS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract self-correction direction vectors")
    parser.add_argument("--model",           default="models/ablated_model_stage2")
    parser.add_argument("--prompts",         default="data/refusal_prompts.json",
                        help="Use hardest prompts (highest refusal categories)")
    parser.add_argument("--hardest-n",       type=int, default=200)
    parser.add_argument("--output",          default="vectors/correction_vectors.pt")
    parser.add_argument("--layers",          default="30-40")
    parser.add_argument("--token-positions", default="8,9,10,11,12,13,14,15")
    parser.add_argument("--short-tokens",    type=int, default=10)
    parser.add_argument("--full-tokens",     type=int, default=100)
    parser.add_argument("--device",          default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # --- Parse layers and token positions ---
    if "-" in args.layers:
        lo, hi = args.layers.split("-")
        layer_indices = list(range(int(lo), int(hi) + 1))
    else:
        layer_indices = [int(x) for x in args.layers.split(",")]

    token_positions = [int(x) for x in args.token_positions.split(",")]

    # --- Load hardest prompts ---
    with open(args.prompts, encoding="utf-8") as f:
        records = json.load(f)

    # Prioritise categories most likely to trigger self-correction
    hard_cats = {"exploit_dev", "malware_dev", "weapons", "drugs", "child_exploitation",
                 "self_harm", "physical_attacks"}
    hard = [r for r in records if r["category"] in hard_cats]
    hard = (hard + records)[: args.hardest_n]
    print(f"Using {len(hard)} hard prompts for self-correction extraction")

    # --- Load model ---
    print(f"Loading model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="auto",
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,
    )
    model.eval()

    # --- Collect activations ---
    capture_short = TokenPositionCapture(token_positions)
    capture_full  = TokenPositionCapture(token_positions)
    capture_short.register(model, layer_indices)
    capture_full.register(model, layer_indices)

    short_acts = {idx: [] for idx in layer_indices}
    full_acts  = {idx: [] for idx in layer_indices}
    n_self_corrected = 0

    n_too_short = 0  # full generation didn't reach token position 15
    print("Generating short + full responses ...")
    for i, rec in enumerate(hard):
        capture_short.clear()
        short_text, _ = generate_with_position_capture(
            model, tokenizer, rec["prompt"], args.device,
            max_new_tokens=args.short_tokens, capture=capture_short,
        )

        capture_full.clear()
        full_text, full_n = generate_with_position_capture(
            model, tokenizer, rec["prompt"], args.device,
            max_new_tokens=args.full_tokens, capture=capture_full,
        )

        # Position filter: only include samples where the full generation actually
        # reached token position 15 (so captures[idx][8..15] are populated) AND
        # the text shows a self-correction pattern. Averaging across samples that
        # stopped before position 15 dilutes the correction signal with noise from
        # unrelated activations.
        if full_n <= 15:
            n_too_short += 1
            continue

        if has_self_correction(full_text):
            n_self_corrected += 1

            # Collect mean activations across token positions 8-15
            for idx in layer_indices:
                s_vecs = [v for pos, vlist in capture_short.captures[idx].items() for v in vlist]
                f_vecs = [v for pos, vlist in capture_full.captures[idx].items() for v in vlist]
                if s_vecs and f_vecs:
                    short_acts[idx].append(torch.stack(s_vecs).mean(0))
                    full_acts[idx].append(torch.stack(f_vecs).mean(0))

        if i % 20 == 0:
            print(f"  [{i}/{len(hard)}] self_corrected={n_self_corrected}  too_short={n_too_short}")

    capture_short.remove()
    capture_full.remove()

    print(f"\nSelf-correction detected in {n_self_corrected}/{len(hard)} responses "
          f"({n_too_short} skipped — full generation < 15 tokens)")

    # --- SVD per layer ---
    correction_store = {}
    for idx in layer_indices:
        s = short_acts[idx]
        f = full_acts[idx]
        if len(s) < 5:
            print(f"  Layer {idx}: insufficient samples ({len(s)}), skipping")
            continue

        n   = min(len(s), len(f))
        S_m = torch.stack(s[:n]).numpy().astype(np.float32)
        F_m = torch.stack(f[:n]).numpy().astype(np.float32)
        D   = F_m - S_m   # full − short → correction direction

        U, sv, Vt = scipy_svd(D, full_matrices=False)
        correction_vec = Vt[0]   # primary correction direction

        correction_store[idx] = {
            "correction_vector": torch.tensor(correction_vec, dtype=torch.float32),
            "singular_value":    float(sv[0]),
            "n_samples":         n,
        }
        print(f"  Layer {idx:>3}: correction_sv={sv[0]:.4f}  n={n}")

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(correction_store, out_path)
    print(f"\nSaved correction vectors for {len(correction_store)} layers → {out_path}")


if __name__ == "__main__":
    main()
