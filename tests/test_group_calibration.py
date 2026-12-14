import pytest
import torch
from compress.compression.group_calibration import GroupCalibration, candidate_table
from compress.compression.groupwise import GroupwiseLinear


def test_calibration_moments_equal_direct_isolated_output_errors():
    torch.manual_seed(6)
    layer = torch.nn.Linear(7, 2, bias=False).double()
    x = torch.randn(29, 7, dtype=torch.float64)
    cal = GroupCalibration(7, 3).update(x)
    split = GroupCalibration(7, 3).update(x[:9]).update(x[9:])
    assert cal.provenance() == split.provenance()
    for i in range(3): torch.testing.assert_close(cal.moment(i), split.moment(i))
    table = candidate_table(layer, cal)
    for group in table:
        for option in group['options']:
            packed = GroupwiseLinear(layer, 3, option['bits'])
            row, start, end = group['row'], group['start'], group['end']
            delta = packed.group_weight(group['group']) - layer.weight[row, start:end].detach()
            empirical = float((x[:, start:end] @ delta).square().mean())
            assert option['error'] == pytest.approx(empirical, abs=1e-12)


def test_empty_nonfinite_or_wrong_width_calibration_fails():
    cal = GroupCalibration(3, 2)
    with pytest.raises(ValueError, match='observations'): cal.moment(0)
    for x in (torch.zeros(0, 3), torch.ones(2, 4), torch.full((2, 3), float('nan'))):
        with pytest.raises(ValueError): cal.update(x)
