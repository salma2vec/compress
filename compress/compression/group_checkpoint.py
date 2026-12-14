"""Versioned safetensors archives for standalone groupwise linear layers."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .bitpack import packed_size, unpack_codes
from .groupwise import GroupwiseLinear, group_layout


def describe(layer):
    return {
        "version": 1,
        "in_features": layer.in_features,
        "out_features": layer.out_features,
        "group_size": layer.group_size,
        "dtype": str(layer.output_dtype).removeprefix("torch."),
        "bias": layer.bias is not None,
        "tensor_bytes": layer.tensor_bytes(),
    }


def validate_archive(metadata, tensors):
    fields = {
        "version",
        "in_features",
        "out_features",
        "group_size",
        "dtype",
        "bias",
        "tensor_bytes",
    }
    if (
        not isinstance(metadata, dict)
        or set(metadata) != fields
        or type(metadata["version"]) is not int
        or metadata["version"] != 1
        or metadata["dtype"] not in ("float32", "float64")
        or type(metadata["bias"]) is not bool
        or type(metadata["tensor_bytes"]) is not int
    ):
        raise ValueError("invalid groupwise archive metadata")
    dimensions = [metadata[key] for key in ("out_features", "in_features", "group_size")]
    if any(type(value) is not int or value < 1 for value in dimensions):
        raise ValueError("invalid matrix dimensions")
    out_features, in_features, group_size = dimensions
    count = out_features * ((in_features + group_size - 1) // group_size)
    # Reject impossible metadata before allocating the Python group layout.
    if not isinstance(tensors.get("bits"), torch.Tensor) or tensors["bits"].numel() != count:
        raise ValueError("group count does not match bounded payload")
    layout = group_layout(out_features, in_features, group_size)
    dtype = getattr(torch, metadata["dtype"])
    names = {"codes", "bits", "scales", "offsets"} | ({"bias"} if metadata["bias"] else set())
    if set(tensors) != names:
        raise ValueError("archive tensor names do not match layout")
    expected = {
        "codes": (torch.uint8, None),
        "bits": (torch.uint8, (len(layout),)),
        "scales": (torch.float32, (len(layout),)),
        "offsets": (torch.int64, (len(layout) + 1,)),
    }
    if metadata["bias"]:
        expected["bias"] = (dtype, (metadata["out_features"],))
    for name, (wanted_dtype, shape) in expected.items():
        tensor = tensors[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.dtype != wanted_dtype
            or tensor.ndim != 1
            or (shape is not None and tuple(tensor.shape) != shape)
        ):
            raise ValueError(f"archive tensor shape/dtype/device mismatch: {name}")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError("archive tensors must be finite")
    if bool((tensors["scales"] <= 0).any()):
        raise ValueError("scales must be positive")
    cursor = 0
    for index, (_, start, end) in enumerate(layout):
        width = int(tensors["bits"][index])
        count = packed_size(end - start, width)
        if int(tensors["offsets"][index]) != cursor:
            raise ValueError("offsets do not match packed layout")
        payload = tensors["codes"][cursor : cursor + count]
        codes = unpack_codes(payload, width, end - start)
        if bool((codes == (1 << width) - 1).any()):
            raise ValueError("reserved symmetric quantization code")
        cursor += count
    if int(tensors["offsets"][-1]) != cursor or tensors["codes"].numel() != cursor:
        raise ValueError("archive payload size does not match offsets")
    if (
        sum(value.numel() * value.element_size() for value in tensors.values())
        != metadata["tensor_bytes"]
    ):
        raise ValueError("archive tensor byte count does not match metadata")
    return layout, dtype


def save_groupwise(layer, path):
    if type(layer) is not GroupwiseLinear:
        raise ValueError("expected a GroupwiseLinear")
    metadata, tensors = describe(layer), dict(layer.state_dict())
    validate_archive(metadata, tensors)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        save_file(
            tensors,
            str(temp),
            metadata={"compress_groupwise": json.dumps(metadata, sort_keys=True)},
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "archive_bytes": path.stat().st_size,
        "tensor_bytes": layer.tensor_bytes(),
    }


def load_groupwise(path, *, max_archive_bytes=512 * 1024 * 1024):
    path = Path(path)
    if (
        type(max_archive_bytes) is not int
        or max_archive_bytes < 1
        or path.stat().st_size > max_archive_bytes
    ):
        raise ValueError("archive exceeds the configured file-size bound")
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        header = archive.metadata()
        if not header or set(header) != {"compress_groupwise"}:
            raise ValueError("not a groupwise archive")
        metadata = json.loads(header["compress_groupwise"])
    tensors = load_file(str(path), device="cpu")
    layout, dtype = validate_archive(metadata, tensors)
    layer = GroupwiseLinear.__new__(GroupwiseLinear)
    nn.Module.__init__(layer)
    layer.in_features, layer.out_features = metadata["in_features"], metadata["out_features"]
    layer.group_size, layer.output_dtype, layer.layout = metadata["group_size"], dtype, layout
    for name in ("codes", "bits", "scales", "offsets", "bias"):
        layer.register_buffer(name, tensors.get(name))
    return layer
