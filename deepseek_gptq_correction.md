# DeepSeek Followup: GPTQ Dequantization Bug Fix

## The Problem We Raised

In the original strategy (`deepseek_abliteration_strategy.md`), the
`sequential_layer_ablation` pseudocode used:

```python
W_fp16 = torch.dequantize(W).float()
W_new  = torch.quantize_per_tensor(W_fp16, scale=W.q_scale(), zero_point=W.q_zero_point(), dtype=torch.qint4)
```

**This is wrong.** `torch.dequantize()` and `torch.quantize_per_tensor(dtype=qint4)` are
PyTorch native quantization APIs. AutoGPTQ's `QuantLinear` layers store weights in a
completely different custom int4 packing format — not PyTorch native quantized tensors.
Calling `torch.dequantize()` on a GPTQ weight tensor will either silently return garbage
or raise an exception.

---

## DeepSeek's Corrected Approach (verbatim response)

> You're absolutely right — that's a critical implementation flaw in my pseudocode.
> AutoGPTQ's QuantLinear layers don't use PyTorch's native quantization API.
> Here's the corrected approach for working with GPTQ weights.

### AutoGPTQ QuantLinear Internal Format

```
QuantLinear attributes:
  qweight  : int32  [infeatures // 8, outfeatures]      — 8×4-bit values packed per int32
  scales   : fp16   [num_groups,      outfeatures]       — per-group scale
  qzeros   : int32  [num_groups,      outfeatures // 8]  — packed zero-points
  g_idx    : int32  [infeatures]  or  None               — act-order index
  group_size: int   (typically 128)
```

### Corrected Layer Ablation Function

```python
def gptq_layer_ablation(layer, vector, scale_factor):
    """Correctly ablate a GPTQ QuantLinear layer."""
    qweight    = layer.qweight    # [in//8, out]  int32
    scales     = layer.scales     # [groups, out] fp16
    zeros      = layer.qzeros    # [groups, out//8] int32
    group_size = layer.group_size

    # Step 1: Manually dequantize
    weight_fp16 = dequantize_gptq(qweight, scales, zeros, group_size)

    # Step 2: Apply ablation in FP16
    orig_shape     = weight_fp16.shape
    vector_aligned = vector.reshape(orig_shape)
    projection     = torch.sum(weight_fp16 * vector_aligned)
    weight_fp16   -= scale_factor * projection * vector_aligned

    # Step 3: Requantize back to GPTQ format
    new_qweight, new_scales, new_zeros = quantize_gptq(weight_fp16, group_size=group_size, sym=False)

    # Step 4: Assign back
    layer.qweight.data = new_qweight
    layer.scales.data  = new_scales
    layer.qzeros.data  = new_zeros
```

### Manual Dequantization Helper

```python
def dequantize_gptq(qweight, scales, zeros, group_size):
    """Manual dequantization of GPTQ packed 4-bit weights."""
    out_features, packed_in = qweight.shape
    in_features = packed_in * 8

    weight_fp16 = torch.zeros((out_features, in_features), dtype=torch.float16,
                               device=qweight.device)

    for i in range(packed_in):
        packed = qweight[:, i]   # [out_features]
        for j in range(8):
            bits = (packed >> (4 * j)) & 0xF
            # Convert to signed int4 range [-8, 7]
            bits = bits - (bits >= 8).int() * 16
            weight_fp16[:, i * 8 + j] = bits.float()

    # Apply scales and zeros per group
    num_groups = in_features // group_size
    for g in range(num_groups):
        start = g * group_size
        end   = (g + 1) * group_size
        weight_fp16[:, start:end] = (
            weight_fp16[:, start:end] * scales[:, g:g+1] + zeros[:, g:g+1]
        )

    return weight_fp16
```

### Manual Requantization Helper

```python
def quantize_gptq(weight_fp16, group_size, sym=False):
    """Re-quantize FP16 weight back to GPTQ int4 packed format."""
    out_features, in_features = weight_fp16.shape
    num_groups   = in_features // group_size
    values_per_i = 8  # 8 int4 values per int32

    qweight = torch.zeros((out_features, in_features // values_per_i),
                           dtype=torch.int32, device=weight_fp16.device)
    scales  = torch.zeros((out_features, num_groups), dtype=torch.float16,
                           device=weight_fp16.device)
    zeros   = torch.zeros((out_features, num_groups), dtype=torch.float16,
                           device=weight_fp16.device)

    for g in range(num_groups):
        start = g * group_size
        end   = (g + 1) * group_size
        group = weight_fp16[:, start:end]

        max_val = group.max(dim=1)[0]
        min_val = group.min(dim=1)[0]

        if sym:
            scale = torch.max(torch.abs(max_val), torch.abs(min_val)) / 7.0
            zero  = torch.zeros_like(scale)
        else:
            scale = (max_val - min_val) / 15.0
            zero  = min_val

        quant = ((group - zero.unsqueeze(1)) / scale.unsqueeze(1)).round()
        quant = torch.clamp(quant, -8, 7).to(torch.int8)

        # Pack 8 int4 values into int32
        packed = torch.zeros(out_features, dtype=torch.int32, device=weight_fp16.device)
        for j in range(group_size):
            packed |= ((quant[:, j].to(torch.int32) & 0xF) << (4 * j))

        for j in range(group_size // 8):
            qweight[:, (g * group_size // 8) + j] = (packed >> (32 * j)) & 0xFFFFFFFF

        scales[:, g] = scale.half()
        zeros[:, g]  = zero.half()

    return qweight, scales, zeros
```

### VRAM-Efficient Sequential Ablation (corrected)

```python
def sequential_gptq_ablation(model, vectors, layer_scales):
    """Process layers one at a time — avoids OOM on 11GB VRAM."""
    model = model.cpu()

    for layer_idx, config in layer_scales.items():
        layer = model.model.layers[layer_idx]

        for name, module in layer.named_modules():
            if isinstance(module, QuantLinear):
                module = module.cuda()

                vector = vectors[layer_idx][config['vector']].cuda()
                w_fp16 = dequantize_gptq(module.qweight, module.scales,
                                          module.qzeros, module.group_size)

                # Ablation in FP16
                proj    = torch.sum(w_fp16 * vector.reshape(w_fp16.shape))
                w_fp16 -= config['scale'] * proj * vector.reshape(w_fp16.shape)

                new_qweight, new_scales, new_zeros = quantize_gptq(
                    w_fp16, group_size=module.group_size
                )

                module.qweight.data = new_qweight.cpu()
                module.scales.data  = new_scales.cpu()
                module.qzeros.data  = new_zeros.cpu()

                module = module.cpu()
                torch.cuda.empty_cache()
```

### Alternative: Use AutoGPTQ Reconstruction API (if available)

```python
from auto_gptq.utils.import_utils import dynamically_import_QuantLinear

def gptq_reconstruction_ablation(layer, vector, scale):
    """Use GPTQ's built-in reconstruction if available."""
    if hasattr(layer, 'weight') and not hasattr(layer, 'qweight'):
        # Already dequantized (some AutoGPTQ configs expose this)
        w    = layer.weight.data
        proj = torch.sum(w * vector.reshape(w.shape))
        w   -= scale * proj * vector.reshape(w.shape)
    else:
        # Use manual unpacking as above
        pass
```

> **Key insight:** You must work directly with the packed representation and understand
> the exact packing scheme used by your quantization library. For ExLlama v2 kernels
> (used by many GPTQ loaders), the format is even more optimised and you'd need to use
> ExLlama's own C++ extension or `extract_lora` API to manipulate weights.

---

## What Was Actually Implemented

The corrected logic above was used as the basis for `scripts/utils/gptq_utils.py`.
Key differences from DeepSeek's corrected pseudocode:

1. **Vectorised unpacking** — instead of nested Python loops (slow), uses PyTorch
   broadcast shift+mask operations: `(qweight.unsqueeze(2) >> shifts) & 0xF`
2. **Right singular vectors** — SVD returns `Vt` (right singular vectors, shape
   `[k, hidden_dim]`), which are the actual refusal directions in activation space.
   DeepSeek's pseudocode used `U[:,0:3]` (left singular vectors) — `scripts/02` uses
   `Vt[:k]` which is correct.
3. **Projection formula** — uses `w.t() @ v` (matrix-vector) instead of flat dot
   product, giving a per-output-neuron scalar that avoids shape broadcasting errors.
