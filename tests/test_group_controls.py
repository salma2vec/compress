import torch

from compress.compression.group_allocation import allocate_groups
from compress.compression.group_calibration import GroupCalibration, candidate_table
from compress.compression.group_controls import output_errors, paired_error_summary, shuffle_plan
from compress.compression.groupwise import GroupwiseLinear


def test_shuffled_allocation_preserves_realized_bytes_across_uneven_tails():
    torch.manual_seed(43)
    layer = torch.nn.Linear(11, 3).double()
    calibration = GroupCalibration(11, 4).update(torch.randn(32, 11, dtype=torch.float64))
    table = candidate_table(layer, calibration, clips=(1.0, 0.9))
    fixed = 8 + 3 * 8
    budget = fixed + sum(next(o["bytes"] for o in g["options"] if o["bits"] == 4) for g in table)
    plan = allocate_groups(table, budget, fixed_bytes=fixed)
    for seed in range(10):
        control = shuffle_plan(table, plan, seed=seed)
        assert (
            GroupwiseLinear(layer, 4, control.bits, clips=control.clips).tensor_bytes()
            == plan.tensor_bytes
        )
        assert control == shuffle_plan(table, plan, seed=seed)


def test_paired_errors_average_within_example_before_uncertainty():
    layer = torch.nn.Linear(5, 3).double()
    packed = GroupwiseLinear(layer, 3, 4)
    x = torch.randn(7, 4, 5, dtype=torch.float64)
    values = output_errors(layer, packed, x)
    assert values.shape == (7,)
    expected = (layer(x).double() - packed(x).double()).square().mean((1, 2))
    torch.testing.assert_close(values, expected)
    summary = paired_error_summary(values - values)
    assert summary["mean"] == 0 and summary["ci95_normal"] == [0, 0]
