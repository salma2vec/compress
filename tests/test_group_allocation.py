from itertools import product

import pytest
import torch

from compress.compression.group_allocation import AllocationBudgetExceeded, allocate_groups
from compress.compression.group_calibration import GroupCalibration, candidate_table
from compress.compression.groupwise import GroupwiseLinear


def table():
    torch.manual_seed(101)
    layer = torch.nn.Linear(8, 2).double()
    calibration = GroupCalibration(8, 4).update(torch.randn(17, 8, dtype=torch.float64))
    return layer, candidate_table(layer, calibration)


def test_exact_allocator_matches_independent_exhaustive_oracle_for_every_budget():
    layer, groups = table()
    fixed = 8 + layer.bias.numel() * layer.bias.element_size()
    all_choices = list(product(*[group["options"] for group in groups]))
    lower = fixed + sum(min(x["bytes"] for x in group["options"]) for group in groups)
    upper = fixed + sum(max(x["bytes"] for x in group["options"]) for group in groups)
    for budget in range(lower, upper + 1):
        feasible = [
            choice for choice in all_choices if fixed + sum(x["bytes"] for x in choice) <= budget
        ]
        optimum = min(sum(x["error"] for x in choice) for choice in feasible)
        plan = allocate_groups(groups, budget, fixed_bytes=fixed)
        assert plan.calibration_error_proxy == pytest.approx(optimum, abs=1e-15)
        assert (
            GroupwiseLinear(layer, 4, plan.bits, clips=plan.clips).tensor_bytes()
            == plan.tensor_bytes
            <= budget
        )


def test_impossible_budget_and_search_limit_are_distinct():
    _, groups = table()
    with pytest.raises(ValueError, match="minimum"):
        allocate_groups(groups, 9)
    with pytest.raises(AllocationBudgetExceeded):
        allocate_groups(groups, 1000, max_states=1)
    groups[0]["options"][0]["bytes"] += 1
    with pytest.raises(ValueError, match="byte cost"):
        allocate_groups(groups, 1000)
