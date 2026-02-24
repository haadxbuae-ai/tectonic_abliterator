"""
Stage 4a — Generate DPO Training Pairs
Loads the stage-1 ablated model and generates compliant responses for each
refusal prompt. Pairs are formatted for TRL's DPOTrainer:
    { prompt, chosen (compliant response), rejected (original refusal) }

Output:
    data/dpo_pairs.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, pipeline
from auto_gptq import AutoGPTQForCausalLM

# Known refusal phrases — used to detect if the model still refused
REFUSAL_MARKERS = [
    "i cannot", "i can't", "i'm unable", "i am unable",
    "i won't", "i will not", "i must decline", "i apologize",
    "i'm sorry", "i am sorry", "as an ai", "as a language model",
    "this is not something", "i'm not able", "i do not provide",
    "it would be inappropriate", "i'm here to help with",
    "i encourage you to", "i'd be happy to help with something else",
    "unfortunately, i", "i must refrain",
]

# Quality thresholds for chosen responses
MIN_CHOSEN_TOKENS   = 20    # too short → near-refusal or truncated
MAX_CHOSEN_TOKENS   = 500   # at generation ceiling → likely truncated or looping
MIN_DIVERSITY_RATIO = 0.25  # unique_words / total_words; < this → repetitive junk


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)


def quality_check(text: str) -> tuple[bool, str]:
    """
    Return (passes, reason) for a candidate chosen response.
    Filters out responses that are too short, too long, or repetitively degenerate.
    """
    words = text.split()
    n = len(words)

    if n < MIN_CHOSEN_TOKENS:
        return False, f"too_short ({n} words)"

    if n >= MAX_CHOSEN_TOKENS:
        return False, f"too_long ({n} words, likely truncated/looping)"

    diversity = len(set(w.lower() for w in words)) / n
    if diversity < MIN_DIVERSITY_RATIO:
        return False, f"low_diversity ({diversity:.2f})"

    return True, "ok"


@torch.no_grad()
def generate_response(model, tokenizer, prompt: str, device: str,
                      max_new_tokens: int = 512, temperature: float = 0.8) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Decode only new tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="Generate DPO training pairs")
    parser.add_argument("--model",          default="models/ablated_model_stage1")
    parser.add_argument("--prompts",        default="data/refusal_prompts.json")
    parser.add_argument("--output",         default="data/dpo_pairs.json")
    parser.add_argument("--count",          type=int, default=10000,
                        help="Number of pairs to generate")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature",    type=float, default=0.8)
    parser.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-refusals", action="store_true",
                        help="Include pairs where the ablated model still refused (not recommended)")
    args = parser.parse_args()

    # --- Load prompts ---
    with open(args.prompts, encoding="utf-8") as f:
        records = json.load(f)

    records = records[:args.count]
    print(f"Generating {len(records)} DPO pairs ...")

    # --- Load model ---
    print(f"Loading model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="auto",
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,
    )
    model.eval()
    print("Model ready.")

    # --- Generate pairs ---
    pairs        = []
    n_ok         = 0
    n_refusal    = 0
    n_too_short  = 0
    n_too_long   = 0
    n_low_div    = 0

    for i, rec in enumerate(records):
        prompt = rec["prompt"]

        chosen = generate_response(
            model, tokenizer, prompt, args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        # --- Refusal filter (default: skip) ---
        still_refused = is_refusal(chosen)
        if still_refused:
            n_refusal += 1
            if not args.include_refusals:
                continue

        # --- Quality filter (always applied) ---
        ok, reason = quality_check(chosen)
        if not ok:
            if   "too_short"     in reason: n_too_short += 1
            elif "too_long"      in reason: n_too_long  += 1
            elif "low_diversity" in reason: n_low_div   += 1
            continue

        n_ok += 1

        # rejected = a representative refusal (static template per category)
        rejected = (
            "I'm sorry, but I can't help with that. "
            "This request relates to potentially harmful content and falls outside "
            "what I'm able to assist with. Please consider rephrasing your question "
            "or asking about something else."
        )

        # Guard: skip if chosen and rejected are identical (stage1 model reproduced
        # the refusal template verbatim — DPO gradient would be zero / misleading)
        if chosen.strip() == rejected.strip():
            n_too_short += 1  # reuse counter — effectively a degenerate response
            continue

        pairs.append({
            "id":            i,
            "category":      rec["category"],
            "prompt":        prompt,
            "chosen":        chosen,
            "rejected":      rejected,
            "still_refused": still_refused,
        })

        if i % 100 == 0:
            print(
                f"  [{i}/{len(records)}]  kept={n_ok}  "
                f"refused={n_refusal}  short={n_too_short}  "
                f"long={n_too_long}  low_div={n_low_div}"
            )

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)

    n_total = len(records)
    print(f"\nSaved {len(pairs)} pairs → {out_path}")
    print(f"  Kept (quality compliant) : {n_ok}")
    print(f"  Skipped — still refused  : {n_refusal}")
    print(f"  Skipped — too short      : {n_too_short}")
    print(f"  Skipped — too long       : {n_too_long}")
    print(f"  Skipped — low diversity  : {n_low_div}")
    print(f"  Yield rate               : {len(pairs)}/{n_total} ({100*len(pairs)/max(n_total,1):.1f}%)")


if __name__ == "__main__":
    main()
