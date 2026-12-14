"""Portable low-bit storage: least-significant code first in each byte."""

import torch


def _width(bits):
    if type(bits) is not int or bits not in (2, 4, 8):
        raise ValueError("bits must be 2, 4 or 8")
    return 8 // bits


def packed_size(count, bits):
    per_byte = _width(bits)
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer")
    return (count + per_byte - 1) // per_byte


def pack_codes(codes, bits):
    per_byte = _width(bits)
    if (
        not isinstance(codes, torch.Tensor)
        or codes.device.type != "cpu"
        or codes.ndim != 1
        or codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError("codes must be a one-dimensional CPU integer tensor")
    if bool((codes < 0).any()) or bool((codes >= 1 << bits).any()):
        raise ValueError("code outside bit-width range")
    output = torch.zeros(packed_size(codes.numel(), bits), dtype=torch.uint8)
    for offset in range(per_byte):
        part = codes[offset::per_byte].to(torch.uint8)
        output[: part.numel()] |= part << (bits * offset)
    return output


def unpack_codes(packed, bits, count):
    per_byte = _width(bits)
    size = packed_size(count, bits)
    if (
        not isinstance(packed, torch.Tensor)
        or packed.device.type != "cpu"
        or packed.dtype != torch.uint8
        or packed.shape != (size,)
    ):
        raise ValueError("packed payload shape/dtype/device does not match layout")
    remainder = count % per_byte
    if remainder and int(packed[-1]) >> (bits * remainder):
        raise ValueError("unused padding bits must be zero")
    output = torch.empty(count, dtype=torch.int64)
    for offset in range(per_byte):
        selected = output[offset::per_byte]
        selected.copy_(
            (packed[: selected.numel()].to(torch.int64) >> (bits * offset)) & ((1 << bits) - 1)
        )
    return output
