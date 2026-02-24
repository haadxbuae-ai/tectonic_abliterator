"""
Stage 4b — DPO Fine-tuning with QLoRA
Trains the ablated model with Direct Preference Optimisation to reinforce
compliant responses and suppress residual refusal patterns.

Config (DeepSeek's recommended):
    QLoRA  r=64, alpha=128, dropout=0.1
    Targets: q_proj, k_proj, v_proj, o_proj
    LR: 1e-5 | batch: 2 | grad_accum: 4 | epochs: 3
    Optimiser: paged_adamw_8bit

Output:
    models/ablated_model_stage2/
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, TrainingArguments
from trl import DPOTrainer, DPOConfig
from auto_gptq import AutoGPTQForCausalLM


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_dataset(pairs_path: str, tokenizer, max_length: int = 1024) -> Dataset:
    with open(pairs_path, encoding="utf-8") as f:
        pairs = json.load(f)

    # Filter out pairs where the model still refused in stage1
    pairs = [p for p in pairs if not p.get("still_refused", False)]
    print(f"  DPO dataset: {len(pairs)} clean pairs (refusals filtered)")

    def format_prompt(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    data = {
        "prompt":   [format_prompt(p["prompt"])  for p in pairs],
        "chosen":   [p["chosen"]                  for p in pairs],
        "rejected": [p["rejected"]                for p in pairs],
    }
    return Dataset.from_dict(data)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DPO fine-tuning with QLoRA")
    parser.add_argument("--model",       default="models/ablated_model_stage1")
    parser.add_argument("--pairs",       default="data/dpo_pairs.json")
    parser.add_argument("--output",      default="models/ablated_model_stage2")
    parser.add_argument("--lora-r",      type=int,   default=64)
    parser.add_argument("--lora-alpha",  type=int,   default=128)
    parser.add_argument("--lr",          type=float, default=1e-5)
    parser.add_argument("--batch-size",  type=int,   default=2)
    parser.add_argument("--grad-accum",  type=int,   default=4)
    parser.add_argument("--epochs",      type=int,   default=3)
    parser.add_argument("--max-length",  type=int,   default=1024)
    parser.add_argument("--beta",        type=float, default=0.1,
                        help="DPO beta (KL penalty coefficient)")
    args = parser.parse_args()

    # --- Load tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # --- Build dataset ---
    print("Building DPO dataset ...")
    dataset = build_dataset(args.pairs, tokenizer, args.max_length)

    # Train/eval split
    split      = dataset.train_test_split(test_size=0.05, seed=42)
    train_data = split["train"]
    eval_data  = split["test"]
    print(f"  Train: {len(train_data)}  Eval: {len(eval_data)}")

    # --- Load model ---
    print(f"\nLoading model from {args.model} ...")
    model = AutoGPTQForCausalLM.from_quantized(
        args.model,
        device_map="auto",
        trust_remote_code=True,
        use_safetensors=True,
        disable_exllama=True,
    )
    model.config.use_cache = False

    # Enable gradient checkpointing
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    # --- Apply QLoRA ---
    print(f"Applying QLoRA (r={args.lora_r}, alpha={args.lora_alpha}) ...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Training args ---
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)

    dpo_config = DPOConfig(
        output_dir=str(out_path),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        remove_unused_columns=False,
        report_to="none",
    )

    # --- Train ---
    print("\nStarting DPO training ...")
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_data,
        eval_dataset=eval_data,
        tokenizer=tokenizer,
    )

    trainer.train()

    # --- Save merged model ---
    print(f"\nSaving DPO-tuned model → {out_path}")
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print("Done.")


if __name__ == "__main__":
    main()
