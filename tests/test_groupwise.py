import pytest
import torch

from compress.compression.bitpack import pack_codes, packed_size, unpack_codes
from compress.compression.groupwise import GroupwiseLinear, group_storage_bytes


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("count", [0, 1, 3, 4, 7, 19])
def test_bitpack_matches_independent_python_layout(bits, count):
    codes = torch.arange(count) % (1 << bits)
    actual = pack_codes(codes, bits)
    expected = bytearray(packed_size(count, bits))
    for index, code in enumerate(codes.tolist()):
        expected[index // (8 // bits)] |= code << ((index % (8 // bits)) * bits)
    assert actual.tolist() == list(expected)
    assert torch.equal(unpack_codes(actual, bits, count), codes)


def test_codec_rejects_padding_overflow_and_noninteger_codes():
    with pytest.raises(ValueError, match="padding"):
        unpack_codes(torch.tensor([255], dtype=torch.uint8), 2, 3)
    for codes, bits in [(torch.tensor([4]), 2), (torch.tensor([-1]), 4), (torch.ones(2), 4)]:
        with pytest.raises(ValueError):
            pack_codes(codes, bits)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mixed_groups_odd_tail_and_arbitrary_batch_match_dense_oracle(dtype):
    torch.manual_seed(29)
    linear = torch.nn.Linear(11, 3).to(dtype=dtype)
    packed = GroupwiseLinear(linear, group_size=4, bits=[2, 4, 8] * 3)
    x = torch.randn(2, 5, 11, dtype=dtype)
    expected = torch.nn.functional.linear(x, packed.dequantize_weight(), packed.bias)
    torch.testing.assert_close(packed(x), expected)
    assert list(packed.parameters()) == []
    expected_bytes = (
        sum(
            group_storage_bytes(end - start, int(width))
            for (_, start, end), width in zip(packed.layout, packed.bits)
        )
        + 8
        + 3 * torch.empty((), dtype=dtype).element_size()
    )
    assert packed.tensor_bytes() == expected_bytes
    # Forward must not materialize a complete floating-point weight matrix.
    packed.dequantize_weight = lambda: (_ for _ in ()).throw(AssertionError("full weight"))
    torch.testing.assert_close(packed(x), expected)


def test_zero_groups_and_reserved_code_rejection():
    layer = torch.nn.Linear(3, 1, bias=False)
    layer.weight.data.zero_()
    packed = GroupwiseLinear(layer, 3, 2)
    assert torch.equal(packed(torch.ones(2, 3)), torch.zeros(2, 1))
    packed.codes[0] = 3
    with pytest.raises(ValueError, match="reserved"):
        packed(torch.ones(2, 3))
