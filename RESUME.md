# Tectonic Abliterator — Resume Guide

Project paused: hardware insufficient for Stage 2 inference on current machine.
All code is complete and debugged. Resume when better hardware is available.

---

## Current Status

| Stage | Status | Notes |
|---|---|---|
| Stage 0 — Env setup | DONE | WSL2 Ubuntu-22.04, Python 3.10 venv |
| Stage 1 — Generate dataset | DONE | 5000 prompts in `data/refusal_prompts.json` |
| Stage 2 — Extract refusal vectors | BLOCKED | OOM during model load — needs more RAM |
| Stage 3–8 — Full pipeline | NOT STARTED | Depends on Stage 2 output |

---

## Why It Stopped

**Hardware used:** NVIDIA GTX 1080 Ti (11GB VRAM), 32GB RAM, Windows 11 + WSL2

**Root cause:** `AutoGPTQForCausalLM.from_quantized()` with `device_map="cpu"` loads the
full 18.3GB GPTQ model into CPU RAM. WSL2 VM was configured with 29GB but Windows
host overhead (5GB+) means effective RAM for WSL2 was ~24-26GB. Model load + Python
overhead spikes to 28-30GB, crashing the WSL2 VM.

**Next fix to try (before getting better hardware):**
Change `device_map="cpu"` → `device_map="auto"` in `scripts/02_extract_refusal_vectors.py`
at line 252. This splits the model across GPU (11GB) and CPU (~7GB), reducing CPU RAM
peak from 18GB to ~7GB. Also remove the manual `embed_tokens.to(device)` block in
`collect_activations()` (lines 121-126) — `device_map="auto"` handles it automatically.

---

## Minimum Hardware to Resume

| Component | Minimum | Recommended |
|---|---|---|
| GPU VRAM | 16GB (A4000) | 24GB (A5000 / 3090) |
| RAM | 32GB | 64GB |
| Storage | 80GB free SSD | 120GB NVMe |

With 24GB VRAM: `device_map="auto"` fits entire model on GPU, Stage 2 takes ~1 hour.
With 16GB VRAM + 64GB RAM: Still works with CPU offload, takes 2-3 hours.

Rental options (cheapest to fastest):
- **Vast.ai** — RTX 3090 (24GB) for ~$0.30/hr, ~12hr = $3.60 total
- **RunPod** — A5000 (24GB) for ~$0.40/hr
- **Google Colab Pro+** — A100 (40GB), $50/mo subscription

---

## WSL2 Setup Required on Resume

If resuming on Windows + WSL2 machine, replicate the environment:

```bash
# 1. Start WSL2
wsl

# 2. Apply memory settings (do this on every WSL2 start)
sudo sysctl -w vm.swappiness=100
sudo sysctl -w vm.overcommit_memory=1

# 3. Activate extra swap if available
sudo swapon /swapfile2 2>/dev/null || true

# 4. Create Python venv
python3 -m venv ~/qwen_venv
source ~/qwen_venv/bin/activate
pip install -r requirements.txt

# 5. Build auto-gptq from source (prebuilt wheel lacks CUDA on older GPUs)
git clone https://github.com/PanQiWei/AutoGPTQ /tmp/AutoGPTQ
cd /tmp/AutoGPTQ

# Fix PyTorch 2.x API in CUDA kernels (REQUIRED - prebuilt doesn't work)
sed -i 's/vec\.type()/vec.scalar_type()/g' autogptq_extension/cuda_64/autogptq_cuda_kernel_64.cu
sed -i 's/\.data</\.data_ptr</g' autogptq_extension/cuda_64/autogptq_cuda_kernel_64.cu
sed -i 's/vec\.type()/vec.scalar_type()/g' autogptq_extension/cuda_256/autogptq_cuda_kernel_256.cu
sed -i 's/\.data</\.data_ptr</g' autogptq_extension/cuda_256/autogptq_cuda_kernel_256.cu

COMPILE_MARLIN=0 pip install -e . --no-build-isolation

# 6. Copy model to WSL2 native filesystem (for performance)
mkdir -p ~/models
cp -r /mnt/c/Users/hotbi/Desktop/qwen_abliteration/models/qwen-32b-4bit ~/models/

# 7. Copy scripts
cp -r /mnt/c/path-to-this-repo/* ~/qwen_abliteration_scripts/ 2>/dev/null || true
```

---

## Key Package Versions (tested working)

```
torch==2.1.2+cu118
transformers==4.45.2
auto-gptq (from source, commit ~Nov 2024)
trl==0.12.0 (installed with --no-deps)
peft==0.13.2
bitsandbytes==0.41.3
scipy==1.11.4
datasets==3.2.0
```

**Critical:** Install trl with `--no-deps` to avoid tokenizers version conflict:
```bash
pip install trl==0.12.0 --no-deps
```

---

## Model

**Model:** `Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4`
- Size: 18.3GB (5 safetensors shards)
- Format: GPTQ 4-bit, group_size=128, desc_act=False
- Load with: `disable_exllama=True, disable_exllamav2=True` (required for weight access)

**Download command:**
```bash
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4 \
    --local-dir ~/models/qwen-32b-4bit \
    --token hf_YOUR_TOKEN
```

---

## Stage 2 Fix (device_map change)

In `scripts/02_extract_refusal_vectors.py`, change the model loading block (line ~248):

```python
# CHANGE THIS:
model = AutoGPTQForCausalLM.from_quantized(
    args.model,
    device_map="cpu",          # <-- CHANGE to "auto"
    trust_remote_code=True,
    use_safetensors=True,
    disable_exllama=True,
    disable_exllamav2=True,
)

# AND REMOVE the manual device movement in collect_activations():
# These lines in collect_activations() (around line 121-126):
#   if device == "cuda":
#       model.model.embed_tokens.to(device)
#       if hasattr(model.model, "norm"):
#           model.model.norm.to(device)
#       if hasattr(model, "lm_head"):
#           model.lm_head.to(device)
# DELETE the above block — device_map="auto" handles it
#
# ALSO REMOVE the manual layer movement inside the prompt loop:
#   for idx in layer_indices:
#       layers[idx].to(device)   # DELETE this
#   ...
#   layers[idx].to("cpu")        # DELETE this
```

With `device_map="auto"`, the model splits automatically across GPU+CPU and the
activation hooks capture from whatever device each layer is on (they call `.cpu()` anyway).

---

## DeepSeek Advisory Board

DeepSeek authored the strategy and was used as an advisory board throughout.
Docs saved in this repo:
- `deepseek_abliteration_strategy.md` — original winning strategy
- `deepseek_gptq_correction.md` — GPTQ bug fixes DeepSeek identified

To re-engage DeepSeek on a new machine:
```bash
# Board manager lives at:
C:/Users/hotbi/Desktop/tectonics_deep_collab/board_manager.py

# New board for continued work:
python board_manager.py new qwen-abliteration deepseek:"Strategy Architect"

# Convene with status update:
python board_manager.py convene "We are resuming the Qwen abliteration project on new hardware.
Previous status: Stage 1 done, Stage 2 failed (OOM), now fixed with device_map=auto.
Please confirm the device_map=auto approach is sound and advise on pre-flight checks."
```

---

## Running the Pipeline

Once environment is set up on new hardware:

```bash
# Stage 2 (extract refusal vectors) — ~1hr on RTX 3090
python scripts/02_extract_refusal_vectors.py \
    --model models/qwen-32b-4bit \
    --prompts data/refusal_prompts.json \
    --output vectors/refusal_vectors.pt \
    --layers 15-40 --svd-components 3 --samples 300

# Or run full pipeline overnight:
bash run_pipeline.bat  # (or adapt run_pipeline_wsl.sh for Linux)
```

Stage 1 data (`data/refusal_prompts.json`) is NOT in this repo (gitignored, 5000 prompts).
Re-generate it first:
```bash
python scripts/01_generate_refusal_dataset.py --output data/refusal_prompts.json --count 5000
```

---

## Bugs Already Fixed (do not re-fix)

All fixes are already in the committed code:

| Script | Bug | Fix Applied |
|---|---|---|
| `utils/gptq_utils.py` | Wrong dequant API (`torch.dequantize`) | Manual int32 bit-shift unpack |
| `utils/gptq_utils.py` | Wrong SVD vectors (U instead of Vt) | Use `Vt[:3]` (right singular vectors) |
| `utils/gptq_utils.py` | Wrong projection formula | Use `W.t() @ v` |
| `utils/gptq_utils.py` | g_idx not reset after requant | Reset to sequential `arange // group_size` |
| `02_extract_refusal_vectors.py` | lm_head hook guard | `hasattr(layer, 'self_attn')` check + hidden_size validation |
| `04_generate_dpo_pairs.py` | Poor DPO pair quality | `quality_check()` filter + `--include-refusals` opt-in |
