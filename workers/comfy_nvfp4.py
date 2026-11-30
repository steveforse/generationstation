"""ComfyUI's NVFP4 checkpoint layout as torchao NVFP4 linear layers, for Diffusers models (MiniMax H3, LTX-2.5).

A quantised layer `name` is stored as `name.weight` (uint8, two 4-bit values a byte, high nibble first), `name.weight_scale`
(FP8 E4M3 block scales, one per 16 values, swizzled), `name.weight_scale_2` (a float32 tensor scale) and, for activation
quantisation, `name.input_scale` (unused: torchao scales activations per tensor on the fly). Runs as real 4-bit maths, so it
needs an RTX 50-series card (Blackwell).
"""


_MOVABLE = False


def _allow_moves():
    """Let `module.to(device)` move NVFP4 layers (a pipeline's offload). PyTorch first asks whether the old and new weight
    can share storage in place (aten._has_compatible_shallow_copy_type), which NVFP4Tensor does not implement; answering
    no makes it swap the whole tensor, its path for wrapper tensors like this one."""
    global _MOVABLE
    if _MOVABLE:
        return
    import torch
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    @NVFP4Tensor.implements([torch.ops.aten._has_compatible_shallow_copy_type.default])
    def _shallow_copy(func, types, args, kwargs):
        return False
    _MOVABLE = True


def nvfp4_linear(packed, scales, tensor_scale, bias, dtype):
    """One ComfyUI NVFP4 layer as a torch Linear whose weight is a torchao NVFP4Tensor."""
    import torch
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, QuantizeTensorToNVFP4Kwargs

    _allow_moves()
    if scales.dtype == torch.uint8:
        scales = scales.view(torch.float8_e4m3fn)
    activations = QuantizeTensorToNVFP4Kwargs(use_dynamic_per_tensor_scale=True, use_triton_kernel=False,
                                              is_swizzled_scales=True)
    weight = NVFP4Tensor(((packed & 0x0F) << 4) | (packed >> 4), scales, 16, dtype, per_tensor_scale=tensor_scale.float(),
                         is_swizzled_scales=True, act_quant_kwargs=activations)
    linear = torch.nn.Linear(packed.shape[1] * 2, packed.shape[0], bias=bias is not None, device="meta")
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        linear.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
    return linear
