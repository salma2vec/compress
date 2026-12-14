import copy

import pytest
import torch

from compress.compression.group_checkpoint import (
    describe,
    load_groupwise,
    save_groupwise,
    validate_archive,
)
from compress.compression.groupwise import GroupwiseLinear


def packed():
    torch.manual_seed(19)
    return GroupwiseLinear(torch.nn.Linear(7, 2).double(), 3, [2, 4, 8] * 2)


def test_archive_roundtrip_preserves_codes_outputs_and_rng(tmp_path):
    layer = packed()
    path = tmp_path / "layer.safetensors"
    info = save_groupwise(layer, path)
    before = torch.get_rng_state()
    restored = load_groupwise(path)
    assert torch.equal(torch.get_rng_state(), before)
    x = torch.randn(11, 7, dtype=torch.float64)
    torch.testing.assert_close(layer(x), restored(x), rtol=0, atol=0)
    assert info["archive_bytes"] > info["tensor_bytes"] == restored.tensor_bytes()
    for name, value in layer.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])
    with pytest.raises(ValueError, match="file-size"):
        load_groupwise(path, max_archive_bytes=1)


@pytest.mark.parametrize(
    "fault", ["offset", "scale", "bit", "reserved", "padding", "bytes", "shape", "extra", "huge"]
)
def test_malformed_storage_rejected(fault):
    layer = packed()
    metadata = describe(layer)
    tensors = copy.deepcopy(layer.state_dict())
    if fault == "offset":
        tensors["offsets"][1] += 1
    if fault == "scale":
        tensors["scales"][0] = 0
    if fault == "bit":
        tensors["bits"][0] = 3
    if fault == "reserved":
        tensors["codes"][0] |= 3
    if fault == "padding":
        tensors["codes"][0] |= 192
    if fault == "bytes":
        metadata["tensor_bytes"] += 1
    if fault == "shape":
        tensors["bias"] = tensors["bias"][:1]
    if fault == "huge":
        metadata["out_features"] = 10**12
    if fault == "extra":
        tensors["extra"] = torch.zeros(1)
    with pytest.raises(ValueError):
        validate_archive(metadata, tensors)
