import pytest
import torch
from compress.compression.bitpack import pack_codes, unpack_codes, packed_size


@pytest.mark.parametrize('bits', [2, 4, 8])
@pytest.mark.parametrize('count', [0, 1, 3, 4, 7, 19])
def test_bitpack_matches_independent_python_layout(bits, count):
    codes = torch.arange(count) % (1 << bits)
    actual = pack_codes(codes, bits)
    expected = bytearray(packed_size(count, bits))
    for index, code in enumerate(codes.tolist()):
        expected[index // (8 // bits)] |= code << ((index % (8 // bits)) * bits)
    assert actual.tolist() == list(expected)
    assert torch.equal(unpack_codes(actual, bits, count), codes)


def test_codec_rejects_padding_overflow_and_noninteger_codes():
    with pytest.raises(ValueError, match='padding'):
        unpack_codes(torch.tensor([255], dtype=torch.uint8), 2, 3)
    for codes, bits in [(torch.tensor([4]), 2), (torch.tensor([-1]), 4), (torch.ones(2), 4)]:
        with pytest.raises(ValueError):
            pack_codes(codes, bits)
