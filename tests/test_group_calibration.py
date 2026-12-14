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
    for i in range(3):
        torch.testing.assert_close(cal.moment(i), split.moment(i))
    table = candidate_table(layer, cal)
    for group in table:
        for option in group["options"]:
            packed = GroupwiseLinear(layer, 3, option["bits"])
            row, start, end = group["row"], group["start"], group["end"]
            delta = packed.group_weight(group["group"]) - layer.weight[row, start:end].detach()
            empirical = float((x[:, start:end] @ delta).square().mean())
            assert option["error"] == pytest.approx(empirical, abs=1e-12)


def test_empty_nonfinite_or_wrong_width_calibration_fails():
    cal = GroupCalibration(3, 2)
    with pytest.raises(ValueError, match="observations"):
        cal.moment(0)
    for x in (torch.zeros(0, 3), torch.ones(2, 4), torch.full((2, 3), float("nan"))):
        with pytest.raises(ValueError):
            cal.update(x)


def test_clipping_uses_calibration_energy_and_retains_every_grid_outcome():
    layer = torch.nn.Linear(3, 1, bias=False).double()
    layer.weight.data.copy_(torch.tensor([[10.0, 1.0, 1.0]]))
    x = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    cal = GroupCalibration(3, 3).update(x)
    untuned = candidate_table(layer, cal, widths=(2,))
    tuned = candidate_table(layer, cal, widths=(2,), clips=(1.0, 0.1))
    option = tuned[0]["options"][0]
    assert option["clip"] == 0.1 and option["error"] == 0
    assert untuned[0]["options"][0]["error"] > 0
    assert len(option["clipping_trials"]) == 2
    packed = GroupwiseLinear(layer, 3, 2, clips=(option["clip"],))
    torch.testing.assert_close(packed(x), layer(x), rtol=0, atol=0)
    # No quality claim on a different activation distribution.
    heldout = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    assert float((packed(heldout) - layer(heldout)).abs().item()) == 9


def test_grid_with_unclipped_candidate_cannot_worsen_the_calibration_proxy():
    torch.manual_seed(30)
    layer = torch.nn.Linear(9, 3).double()
    cal = GroupCalibration(9, 4).update(torch.randn(31, 9, dtype=torch.float64))
    base, tuned = candidate_table(layer, cal), candidate_table(layer, cal, clips=(1.0, 0.9, 0.7))
    for first, second in zip(base, tuned):
        for a, b in zip(first["options"], second["options"]):
            assert b["error"] <= a["error"]
