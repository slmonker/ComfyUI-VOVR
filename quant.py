"""Optional storage formats for the VOVR DiT transformer blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from .backbones.lora_utils import LoRALinear


class QuantLinear(nn.Module):
    """Symmetric per-output-channel INT8 storage, floating-point computation."""

    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127
        quantized = (weight / scale).round_().clamp_(-127, 127).to(torch.int8)
        # ModelPatcher discovers offloadable leaves via named_parameters().
        # A buffer-only leaf would stay on the GPU during partial offload.
        self.qweight = nn.Parameter(quantized, requires_grad=False)
        self.register_buffer('scale', scale)
        self.bias = linear.bias

    def forward(self, x):
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        weight = self.qweight.to(dtype) * self.scale.to(dtype)
        bias = self.bias.to(dtype) if self.bias is not None else None
        return F.linear(x.to(dtype), weight, bias)


@torch.no_grad()
def set_dit_precision(model, precision):
    """Convert a freshly loaded model once, before creating its ModelPatcher."""
    if precision == 'fp32':
        return
    if precision not in ('bf16', 'int8'):
        raise ValueError(f'Unsupported VOVR DiT precision: {precision}')
    for layer in model.blocks.modules():
        if not isinstance(layer, LoRALinear):
            continue
        if precision == 'int8':
            layer.base = QuantLinear(layer.base)
        else:
            layer.base.bfloat16()
        layer.lora_down.bfloat16()
        layer.lora_up.bfloat16()
