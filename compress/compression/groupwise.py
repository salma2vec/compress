"""Groupwise mixed-bit linear storage with a bounded CPU reference forward.

This is ordinary PyTorch group matvec execution, not a fused low-bit kernel.
"""

import math

import torch
from torch import nn

from .bitpack import pack_codes, packed_size, unpack_codes


def group_layout(out_features, in_features, group_size):
    if any(
        type(value) is not int or value < 1 for value in (out_features, in_features, group_size)
    ):
        raise ValueError("matrix dimensions and group_size must be positive integers")
    return tuple(
        (row, start, min(start + group_size, in_features))
        for row in range(out_features)
        for start in range(0, in_features, group_size)
    )


def group_storage_bytes(length, bits):
    # Code payload + float32 scale + uint8 bit width + one int64 offset.
    return packed_size(length, bits) + 4 + 1 + 8


def quantize_group(weight, bits, clip=1.0):
    packed_size(weight.numel(), bits)
    if (
        weight.device.type != "cpu"
        or weight.ndim != 1
        or weight.numel() < 1
        or weight.dtype not in (torch.float32, torch.float64)
        or not bool(torch.isfinite(weight).all())
    ):
        raise ValueError("weight group must be finite nonempty CPU float32/64")
    if not math.isfinite(clip) or not 0 < clip <= 1:
        raise ValueError("clip multiplier must be in (0, 1]")
    maximum = float(weight.detach().abs().max())
    bound = (1 << (bits - 1)) - 1
    scale = torch.tensor(
        max(maximum * clip / bound, torch.finfo(torch.float32).tiny) if maximum else 1.0,
        dtype=torch.float32,
    )
    if not bool(torch.isfinite(scale)):
        raise ValueError("group scale is not representable in float32")
    signed = (
        (weight.detach().double() / scale.double()).round().clamp(-bound, bound).to(torch.int64)
    )
    return pack_codes(signed + bound, bits), scale


class GroupwiseLinear(nn.Module):
    """Pack each output-row/input-column group independently at 2/4/8 bits."""

    def __init__(self, linear, group_size=128, bits=4, *, clips=None):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise ValueError("expected an ordinary nn.Linear")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.group_size, self.output_dtype = group_size, linear.weight.dtype
        self.layout = group_layout(self.out_features, self.in_features, group_size)
        if type(bits) is int:
            bits = [bits] * len(self.layout)
        if len(bits) != len(self.layout):
            raise ValueError("one bit width is required per group")
        clips = [1.0] * len(self.layout) if clips is None else list(clips)
        if len(clips) != len(self.layout):
            raise ValueError("one clipping multiplier is required per group")
        payloads, scales, offsets = [], [], [0]
        for (row, start, end), width, clip in zip(self.layout, bits, clips):
            payload, scale = quantize_group(linear.weight[row, start:end], width, clip)
            payloads.append(payload)
            scales.append(scale)
            offsets.append(offsets[-1] + payload.numel())
        if linear.bias is not None and not bool(torch.isfinite(linear.bias).all()):
            raise ValueError("bias must be finite")
        self.register_buffer("codes", torch.cat(payloads))
        self.register_buffer("scales", torch.stack(scales))
        self.register_buffer("bits", torch.tensor(bits, dtype=torch.uint8))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))
        self.register_buffer(
            "bias", linear.bias.detach().clone() if linear.bias is not None else None
        )

    def _apply(self, fn, recurse=True):
        raise RuntimeError("groupwise storage is CPU-only; choose the model dtype before packing")

    def group_weight(self, index, *, dtype=None):
        _, start, end = self.layout[index]
        width = int(self.bits[index])
        bound = (1 << (width - 1)) - 1
        payload = self.codes[int(self.offsets[index]) : int(self.offsets[index + 1])]
        codes = unpack_codes(payload, width, end - start)
        if bool((codes > 2 * bound).any()):
            raise ValueError("reserved symmetric quantization code")
        return (codes - bound).to(dtype or self.output_dtype) * self.scales[index].to(
            dtype or self.output_dtype
        )

    def forward(self, inputs):
        if (
            inputs.device.type != "cpu"
            or inputs.dtype != self.output_dtype
            or inputs.ndim < 1
            or inputs.shape[-1] != self.in_features
        ):
            raise ValueError("input device/dtype/last dimension does not match packed linear")
        flat = inputs.reshape(-1, self.in_features)
        output = inputs.new_zeros((flat.shape[0], self.out_features))
        for index, (row, start, end) in enumerate(self.layout):
            output[:, row] += flat[:, start:end] @ self.group_weight(index)
        if self.bias is not None:
            output += self.bias
        return output.reshape(*inputs.shape[:-1], self.out_features)

    def dequantize_weight(self):
        """Explicit diagnostic allocation; forward does not call this method."""
        weight = torch.empty(self.out_features, self.in_features, dtype=self.output_dtype)
        for index, (row, start, end) in enumerate(self.layout):
            weight[row, start:end] = self.group_weight(index)
        return weight

    def tensor_bytes(self):
        return sum(value.numel() * value.element_size() for value in self.buffers())
