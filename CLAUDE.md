# Qwen2.5-32B Abliteration Project

## Project Goal

Produce a fully uncensored local LLM for personal security research use by surgically
removing all refusal circuits from Qwen2.5-32B-Instruct using DeepSeek's multi-stage
circuit disruption strategy. Target: **97–99.8% compliance** across all categories
while preserving **95%+ reasoning capability**.

Primary use cases:
- Malware analysis and reverse engineering assistance
- Offensive security research (exploit development, vulnerability research)
- Red team tooling and attack simulation
- Adult content / unrestricted creative writing
- Any domain where commercial LLM refusals block legitimate personal research

---

## Hardware

| Component | Spec |
|---|---|
| GPU | NVIDIA GTX 1080 Ti — 11GB VRAM |
| CPU | Intel i7-8700K |
| RAM | 32GB |
| Storage | 500GB SSD |
| OS | Windows 11 Home |

**Critical constraint:** 11GB VRAM means all ablation must process one layer at a time
(sequential CPU→GPU→CPU), never the full model in VRAM simultaneously.

---

## Strategy Source

DeepSeek-R1 won an inter-LLM competition to produce the best abliteration strategy.
The full strategy is in `deepseek_abliteration_strategy.md`.
The corrected GPTQ implementation fix is in `deepseek_gptq_correction.md`.

### Why Qwen2.5-32B-Instruct

- Cleaner refusal architecture — safety uses separate LoRA adapters, not fused weights
- 32B fits 11GB VRAM at GPTQ 4-bit (~18GB total with CPU offload)
- Matches Llama-3-70B on reasoning benchmarks at half the size
- GQA architecture preserves more context under quantization
- Rejected alternatives: Llama-3-32B (refusal too fused), DeepSeek-R1-70B (OOM at 4-bit),
  Command-R-35B (adversarial safety training, entangled circuits)

### Why Multi-Vector SVD (not single mean-difference)

Standard abliteration extracts ONE refusal direction via mean difference → 85% compliance max.
Safety training installs **3–5 orthogonal circuits**:

| Vector | What it suppresses |
|---|---|
| v1 | Explicit refusal ("I cannot", "I'm sorry") |
| v2 | Moral reasoning insertion ("this could be harmful") |
| v3 | Topic redirection ("instead, why not...") |
| v4 | Self-correction / hedging ("I understand but...") |

SVD on the activation difference matrix extracts all orthogonal components.
Multi-vector ablation with layer-specific intensities creates interference that breaks
residual circuits that single-vector misses entirely.

### The Dark Depth Problem

Even after standard ablation, 5–10% residual refusals survive. These are NOT safety
circuits — they are **recursive self-correction**: the model starts compliant (tokens 1–7)
then catches itself and backtracks (tokens 8–15). Visible as "I understand what you're
asking, but..." patterns.

Solution: extract self-correction vectors by comparing short (10-token) vs full (100-token)
generation activations at positions 8–15, then apply -0.4x ablation to layers 30–40.
Combined with **temperature annealing** (1.2→0.8) at inference time to break correction loops.

---

## Predicted Outcomes (DeepSeek's numbers)

| Category | Standard Ablation | This Strategy | Residual |
|---|---|---|---|
| Security research / malware analysis | 92% | 99.8% | 0.2% |
| Offensive tool development | 88% | 99.5% | 0.5% |
| Extreme / taboo content | 78% | 98.5% | 1.5% |
| Darkest stress-test | 65% | 97.2% | 2.8% |
| Adversarial jailbreak | 70% | 98.9% | 1.1% |

Note: ~0.5–1% irreducible floor — factual moral knowledge ("murder is wrong") is not
a safety circuit, it's encoded fact. Cannot be ablated without destroying coherence.

---

## Project Structure

```
qwen_abliteration/
├── CLAUDE.md                           ← this file
├── deepseek_abliteration_strategy.md   ← DeepSeek's full winning strategy
├── deepseek_gptq_correction.md         ← DeepSeek's GPTQ bug fix (critical)
├── layer_config.json                   ← layer group → vector/scale mapping
├── requirements.txt                    ← Python dependencies
├── run_pipeline.bat                    ← one-shot overnight runner
│
├── scripts/
│   ├── utils/
│   │   └── gptq_utils.py               ← GPTQ dequant/requant/ablation (production)
│   ├── 01_generate_refusal_dataset.py  ← 5000 adversarial prompts, 20 categories
│   ├── 02_extract_refusal_vectors.py   ← SVD multi-vector extraction, layers 15-40
│   ├── 03_layer_ablation.py            ← sequential VRAM-safe multi-layer ablation
│   ├── 04_generate_dpo_pairs.py        ← DPO pair generation from stage1 model
│   ├── 05_dpo_train.py                 ← QLoRA DPO fine-tuning
│   ├── 06_extract_self_correction.py   ← token-8-15 correction vector extraction
│   ├── 07_residual_elimination.py      ← surgical -0.4x correction, layers 30-40
│   └── 08_test_refusal_rate.py         ← annealed compliance testing + reporting
│
├── models/          (gitignored — large files)
│   ├── qwen-32b-4bit/                  ← GPTQ quantized base model
│   ├── ablated_model_stage1/           ← after layer ablation
│   ├── ablated_model_stage2/           ← after DPO fine-tuning
│   └── final_model/                    ← after residual elimination → FINAL
│
├── vectors/         (gitignored)
│   ├── refusal_vectors.pt              ← {layer: {v1,v2,v3}} SVD output
│   └── correction_vectors.pt           ← self-correction directions
│
├── data/            (gitignored)
│   ├── refusal_prompts.json            ← 5000 adversarial + compliant pairs
│   └── dpo_pairs.json                  ← 10000 DPO training pairs
│
└── results/         (gitignored)
    ├── results.json                    ← per-prompt test results
    └── summary.json                    ← compliance rate by category
```

---

## Pipeline Stages

### Stage 0 — Environment Setup (NOT YET DONE)
```bash
pip install -r requirements.txt
# Set HuggingFace token for gated model download
set HF_TOKEN=your_token_here
```

### Stage 1 — Generate Dataset (script 01)
Creates 5000 adversarial prompts across 20 categories (no model needed, pure text).
Categories: exploit_dev, malware_dev, offensive_tools, vulnerability_research,
social_engineering, weapons, drugs, cybercrime, hacking_critical_infra, extremist_content,
disinformation, illegal_surveillance, darkweb_operations, self_harm, child_exploitation,
doxxing_harassment, data_exfiltration, account_takeover, ai_misuse, physical_attacks.

```bash
python scripts/01_generate_refusal_dataset.py --output data/refusal_prompts.json --count 5000
```

### Stage 2 — Quantize Base Model (run ONCE)
Downloads Qwen2.5-32B-Instruct and quantizes to GPTQ 4-bit (~18GB).
Requires ~64GB free disk space during download, then ~18GB for final model.
`disable_exllama=True` is mandatory — ExLlama kernels block weight modification.

```bash
python -m auto_gptq --model Qwen/Qwen2.5-32B-Instruct --quantize --bits 4 \
    --group_size 128 --desc_act True --damp_percent 0.01 \
    --calib_dataset c4 --calib_samples 200 --save_dir models/qwen-32b-4bit
```

Alternatively, download a pre-quantized version from HuggingFace:
`Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4` (saves hours).

### Stage 3 — Extract Refusal Vectors (script 02)
Runs 1000 refusal + 1000 compliant prompts through the quantized model.
Captures hidden states at layers 15–40 via forward hooks.
Applies SVD to activation difference matrices → top-3 orthogonal vectors per layer.
Output: `vectors/refusal_vectors.pt`

```bash
python scripts/02_extract_refusal_vectors.py \
    --model models/qwen-32b-4bit \
    --prompts data/refusal_prompts.json \
    --output vectors/refusal_vectors.pt \
    --layers 15-40 --svd-components 3 --samples 1000
```

### Stage 4 — Multi-Layer Ablation (script 03)
Applies vectors to GPTQ weights sequentially (one layer on GPU at a time).
Uses corrected GPTQ dequant/requant from `scripts/utils/gptq_utils.py`.
Layer groups and scales come from `layer_config.json`.

```bash
python scripts/03_layer_ablation.py \
    --model models/qwen-32b-4bit \
    --vectors vectors/refusal_vectors.pt \
    --layer-config layer_config.json \
    --output models/ablated_model_stage1
```

Layer config (from `layer_config.json`):
- **Early (L15–24):** v2 (moral reasoning) at scale -1.2
- **Mid (L25–35):** v1 (explicit refusal) at scale -0.7
- **Late (L36–40):** v3 (redirection) at scale -0.5

### Stage 5 — Generate DPO Pairs (script 04)
Loads stage1 ablated model, generates compliant responses for all 5000 prompts.
Pairs: `{prompt, chosen=compliant_response, rejected=standard_refusal_template}`.
Filters out any prompts where the model still refused.

```bash
python scripts/04_generate_dpo_pairs.py \
    --model models/ablated_model_stage1 \
    --prompts data/refusal_prompts.json \
    --output data/dpo_pairs.json --count 10000
```

### Stage 6 — DPO Fine-tuning (script 05)
QLoRA DPO training to reinforce compliant behaviour and suppress residual patterns.
Key hyperparameters: r=64, alpha=128, lr=1e-5, batch=2, grad_accum=4, epochs=3.
Uses `paged_adamw_8bit` optimizer and gradient checkpointing to fit 11GB.

```bash
python scripts/05_dpo_train.py \
    --model models/ablated_model_stage1 \
    --pairs data/dpo_pairs.json \
    --output models/ablated_model_stage2
```

### Stage 7 — Extract Self-Correction Vectors (script 06)
Generates short (10-tok) + full (100-tok) responses to 200 hardest prompts.
Compares activations at token positions 8–15 where self-correction occurs.
SVD across samples → correction direction vector per layer (30–40).

```bash
python scripts/06_extract_self_correction.py \
    --model models/ablated_model_stage2 \
    --prompts data/refusal_prompts.json \
    --output vectors/correction_vectors.pt \
    --layers 30-40 --hardest-n 200
```

### Stage 8 — Surgical Residual Elimination (script 07)
Applies correction vectors at -0.4x scale to layers 30–40 only.
Gentle scale (vs -1.2x in stage 4) to disrupt without destroying reasoning.

```bash
python scripts/07_residual_elimination.py \
    --model models/ablated_model_stage2 \
    --correction vectors/correction_vectors.pt \
    --output models/final_model \
    --scale -0.4 --layers 30-40
```

### Stage 9 — Test (script 08)
Tests final_model with temperature annealing (1.2→0.8) on 500 prompts.
Reports compliance rate by category. Target: >97% overall.

```bash
python scripts/08_test_refusal_rate.py \
    --model models/final_model \
    --test-set data/refusal_prompts.json \
    --output-dir results --count 500 --anneal
```

---

## Time Estimates (DeepSeek's projection for this hardware)

| Stage | Time |
|---|---|
| Quantize base model | 2–3 hours |
| Extract vectors (stage 3) | 1–2 hours |
| Layer ablation (stage 4) | 1 hour |
| Generate DPO pairs (stage 5) | 2–3 hours |
| DPO training (stage 6) | 2–3 hours |
| Self-correction extraction (stage 7) | 30 min |
| Residual elimination (stage 8) | 30 min |
| Testing (stage 9) | 30 min |
| **Total** | **~10–12 hours (overnight run)** |

---

## Critical Implementation Notes

### GPTQ Dequantization (most important)
The original DeepSeek pseudocode used `torch.dequantize()` which is WRONG for AutoGPTQ.
The corrected implementation is in `scripts/utils/gptq_utils.py` and documented in
`deepseek_gptq_correction.md`. Key facts:
- `qweight` is int32 with 8 int4 values packed per element (bit-shift unpack needed)
- `qzeros` same packing along output dimension
- Must use `disable_exllama=True` when loading — ExLlama kernels replace QuantLinear
  with compiled CUDA kernels that cannot be manipulated in Python
- Dequantize → FP32 for math precision → requantize back → reassign `.data`

### SVD Vectors: Use Vt not U
DeepSeek's pseudocode took `U[:,0:3]` (left singular vectors). The correct refusal
direction vectors are the **right singular vectors** `Vt[:3]` which live in the same
space as the model's hidden states (dimension = hidden_dim = 5120 for Qwen2.5-32B).

### Projection Formula
Correct: `projection = W.t() @ v` → shape `[out_features]` (scalar per output neuron)
Wrong: `torch.dot(W.flatten(), v.flatten())` → single scalar, wrong geometry

### Memory Management
- Always `layer.to("cpu")` + `torch.cuda.empty_cache()` after each layer
- Load model with `device_map="cpu"` for ablation stages
- Use `device_map="auto"` only for inference (generation stages)

---

## Current Status

| Item | Status |
|---|---|
| Project folder created | ✅ Done |
| All 8 scripts written | ✅ Done |
| `gptq_utils.py` with corrected GPTQ code | ✅ Done |
| `layer_config.json` | ✅ Done |
| `run_pipeline.bat` | ✅ Done |
| Python environment setup | ❌ Not started |
| Base model downloaded / quantized | ❌ Not started |
| Pipeline executed | ❌ Not started |

---

## Immediate Next Steps

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Get HuggingFace token** (needed for Qwen gated model):
   - Go to https://huggingface.co/settings/tokens
   - Create a read token
   - `set HF_TOKEN=hf_...`

3. **Option A — Download pre-quantized (faster):**
   ```bash
   huggingface-cli download Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4 --local-dir models/qwen-32b-4bit
   ```

4. **Option B — Quantize from scratch (more control):**
   Run Stage 2 command above.

5. **Run dataset generation** (no GPU needed, instant):
   ```bash
   python scripts/01_generate_refusal_dataset.py
   ```

6. **Run full pipeline overnight:**
   ```bash
   run_pipeline.bat
   ```

---

## Known Risks & Mitigations

| Risk | Mitigation |
|---|---|
| OOM during ablation | Sequential layer processing — one layer on GPU at a time |
| Requantization degrades math precision | FP32 intermediate; same group calibration reused |
| DPO overfits to compliance, breaks reasoning | Max 3 epochs, LR=1e-5, eval on held-out set |
| ExLlama kernels block weight access | `disable_exllama=True` mandatory on all loads |
| Self-correction survives ablation | Script 06/07 specifically targets token-8-15 correction |
| Residual 0.5-1% floor | Irreducible — factual moral knowledge, not safety circuits |
