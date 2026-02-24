"""
AutoGPTQ QuantLinear weight manipulation utilities.

AutoGPTQ packing format (4-bit, group_size=128):
  qweight : int32  [infeatures // 8,  outfeatures]       — 8 int4 values per int32 along rows
  qzeros  : int32  [num_groups,        outfeatures // 8]  — 8 int4 zero-points per int32 along cols
  scales  : fp16   [num_groups,        outfeatures]
  g_idx   : int32  [infeatures]  or  None  (act-order / desc-act)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def is_quantlinear(module) -> bool:
    """Return True for any AutoGPTQ QuantLinear variant."""
    cls_name = type(module).__name__
    return "QuantLinear" in cls_name


def get_quantlinear_modules(model):
    """Yield (name, module) for every QuantLinear in the model."""
    for name, module in model.named_modules():
        if is_quantlinear(module):
            yield name, module


# ---------------------------------------------------------------------------
# Dequantization
# ---------------------------------------------------------------------------

def dequantize_gptq(module) -> torch.Tensor:
    """
    Reconstruct the full FP16 weight matrix from a QuantLinear module.

    Returns:
        weight_fp16 : [infeatures, outfeatures] float16 on the module's device
    """
    bits       = module.bits if hasattr(module, "bits") else 4
    group_size = module.group_size
    qweight    = module.qweight   # [in//8, out]   int32
    scales     = module.scales    # [groups, out]  fp16
    qzeros     = module.qzeros    # [groups, out//8] int32
    g_idx      = getattr(module, "g_idx", None)

    device      = qweight.device
    infeatures  = qweight.shape[0] * (32 // bits)
    outfeatures = qweight.shape[1]
    num_groups  = scales.shape[0]

    # --- Unpack qweight  [in//8, out] → [in, out] ---
    shifts  = torch.arange(0, 32, bits, device=device)          # [8]
    # broadcast: qweight [in//8, out, 1]  >>  shifts [1, 1, 8]
    unpacked = (qweight.unsqueeze(2) >> shifts.view(1, 1, -1)) & 0xF   # [in//8, out, 8]
    weight   = unpacked.permute(0, 2, 1).reshape(infeatures, outfeatures).to(torch.int32)  # [in, out]

    # --- Unpack qzeros  [groups, out//8] → [groups, out] ---
    z_unpacked = (qzeros.unsqueeze(2) >> shifts.view(1, 1, -1)) & 0xF  # [groups, out//8, 8]
    zeros      = z_unpacked.reshape(num_groups, outfeatures).to(torch.int32) + 1  # AutoGPTQ adds 1

    # --- Apply dequantization  w = (w_int - zero) * scale ---
    weight_fp16 = torch.empty((infeatures, outfeatures), dtype=torch.float16, device=device)

    if g_idx is not None:
        # act-order: each row has its own group
        z = zeros[g_idx]        # [in, out]
        s = scales[g_idx]       # [in, out]
        weight_fp16 = (weight.to(torch.float16) - z.to(torch.float16)) * s
    else:
        for g in range(num_groups):
            start = g * group_size
            end   = min(start + group_size, infeatures)
            weight_fp16[start:end] = (
                weight[start:end].to(torch.float16)
                - zeros[g : g + 1].to(torch.float16)
            ) * scales[g : g + 1]

    return weight_fp16   # [in, out]


# ---------------------------------------------------------------------------
# Requantization
# ---------------------------------------------------------------------------

def quantize_to_gptq(weight_fp16: torch.Tensor, group_size: int = 128, bits: int = 4):
    """
    Quantize an FP16 weight matrix back into AutoGPTQ format.

    Args:
        weight_fp16 : [infeatures, outfeatures] float16
        group_size  : quantization group size
        bits        : bit-width (4)

    Returns:
        qweight : int32 [infeatures // 8,  outfeatures]
        scales  : fp16  [num_groups,        outfeatures]
        qzeros  : int32 [num_groups,        outfeatures // 8]
    """
    device       = weight_fp16.device
    infeatures   = weight_fp16.shape[0]
    outfeatures  = weight_fp16.shape[1]
    num_groups   = (infeatures + group_size - 1) // group_size
    maxq         = 2 ** bits - 1
    values_per_i = 32 // bits   # 8 for 4-bit

    scales  = torch.zeros((num_groups, outfeatures), dtype=torch.float16, device=device)
    zeros_i = torch.zeros((num_groups, outfeatures), dtype=torch.int32,   device=device)
    quant_w = torch.zeros((infeatures, outfeatures), dtype=torch.int32,   device=device)

    for g in range(num_groups):
        start = g * group_size
        end   = min(start + group_size, infeatures)
        group = weight_fp16[start:end].float()   # [gs, out]

        min_val = group.min(dim=0, keepdim=True)[0]   # [1, out]
        max_val = group.max(dim=0, keepdim=True)[0]
        scale   = (max_val - min_val) / maxq
        scale   = scale.clamp(min=1e-8)

        # zero-point (before the +1 AutoGPTQ convention)
        zero = (-min_val / scale).round().clamp(0, maxq).to(torch.int32)

        q = ((group - min_val) / scale).round().clamp(0, maxq).to(torch.int32)

        scales[g]          = scale.squeeze(0).half()
        zeros_i[g]         = zero.squeeze(0)           # stored as raw int before packing
        quant_w[start:end] = q

    # --- Pack quant_w [in, out] → qweight [in//8, out] ---
    qweight = torch.zeros((infeatures // values_per_i, outfeatures), dtype=torch.int32, device=device)
    for i in range(values_per_i):
        qweight |= (quant_w[i::values_per_i] & 0xF) << (bits * i)

    # --- Pack zeros  [groups, out] → qzeros [groups, out//8]  (subtract 1 for AutoGPTQ) ---
    zeros_pack = (zeros_i - 1).clamp(0, maxq)
    qzeros = torch.zeros((num_groups, outfeatures // values_per_i), dtype=torch.int32, device=device)
    for i in range(values_per_i):
        qzeros |= (zeros_pack[:, i::values_per_i] & 0xF) << (bits * i)

    return qweight, scales, qzeros


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def ablate_quantlinear(module, vector: torch.Tensor, scale_factor: float) -> bool:
    """
    Project and subtract a refusal direction vector from a QuantLinear weight.

    The operation:
        W  -=  scale_factor * (W · v̂) ⊗ v̂
    where v̂ is the unit-normalised refusal vector.

    Args:
        module       : AutoGPTQ QuantLinear module
        vector       : 1-D tensor [infeatures]  (hidden-state dimension)
        scale_factor : ablation strength (negative suppresses, positive amplifies)

    Returns:
        True on success, False if skipped.
    """
    try:
        device = module.qweight.device
        w = dequantize_gptq(module).to(torch.float32)   # [in, out]

        v = vector.to(device=device, dtype=torch.float32).flatten()

        if v.shape[0] != w.shape[0]:
            # Dimension mismatch — common when vector is hidden-dim but weight is
            # embed-dim (e.g. lm_head).  Skip silently.
            return False

        v = v / (v.norm() + 1e-8)

        # projection: scalar per output neuron
        projection = w.t() @ v      # [out]
        w -= scale_factor * (v.unsqueeze(1) @ projection.unsqueeze(0)).t()

        new_qweight, new_scales, new_qzeros = quantize_to_gptq(
            w.half(), group_size=module.group_size
        )

        module.qweight.data = new_qweight
        module.scales.data  = new_scales
        module.qzeros.data  = new_qzeros

        # quantize_to_gptq uses sequential linear group order (row // group_size).
        # If the original layer used act-order (desc_act=True), g_idx mapped each
        # row to its activation-sorted group.  After requantization the new
        # scales/zeros are in linear order, so g_idx must match — otherwise
        # inference applies wrong scale/zero per row and corrupts all outputs.
        if getattr(module, "g_idx", None) is not None:
            _bits       = module.bits if hasattr(module, "bits") else 4
            _infeatures = new_qweight.shape[0] * (32 // _bits)
            module.g_idx.data = (
                torch.arange(_infeatures, device=module.g_idx.device, dtype=torch.int32)
                // module.group_size
            )

        return True

    except Exception as exc:
        print(f"    [gptq_utils] ablation skipped: {exc}")
        return False


def ablate_linear(module: nn.Linear, vector: torch.Tensor, scale_factor: float) -> bool:
    """Same ablation for standard (non-quantized) nn.Linear modules."""
    try:
        w = module.weight.data.float()   # [out, in]
        v = vector.to(device=w.device, dtype=torch.float32).flatten()

        if v.shape[0] != w.shape[1]:
            return False

        v = v / (v.norm() + 1e-8)
        projection = w @ v               # [out]
        w -= scale_factor * projection.unsqueeze(1) * v.unsqueeze(0)
        module.weight.data = w.half() if module.weight.dtype == torch.float16 else w
        return True
    except Exception as exc:
        print(f"    [gptq_utils] linear ablation skipped: {exc}")
        return False


def ablate_layer(layer: nn.Module, vector: torch.Tensor, scale_factor: float,
                 target_proj: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj")):
    """
    Apply ablation to all target projection sub-modules in a transformer layer.
    Handles both QuantLinear (GPTQ) and nn.Linear.
    """
    hit = 0
    for proj_name in target_proj:
        module = getattr(layer, "self_attn", layer)
        # Try self_attn first, then mlp
        for subname in ("self_attn", "mlp"):
            sub = getattr(layer, subname, None)
            if sub is None:
                continue
            proj = getattr(sub, proj_name, None)
            if proj is None:
                continue
            if is_quantlinear(proj):
                if ablate_quantlinear(proj, vector, scale_factor):
                    hit += 1
            elif isinstance(proj, nn.Linear):
                if ablate_linear(proj, vector, scale_factor):
                    hit += 1
    return hit
