"""Exact multiple-choice allocation for the stated additive calibration proxy."""

import math
from dataclasses import asdict, dataclass

from .groupwise import group_storage_bytes


class AllocationBudgetExceeded(RuntimeError):
    """The bounded exact search stopped; no optimality result is returned."""


@dataclass(frozen=True)
class GroupPlan:
    bits: tuple[int, ...]
    clips: tuple[float, ...]
    tensor_bytes: int
    budget_bytes: int
    calibration_error_proxy: float
    states_peak: int

    def to_dict(self):
        return asdict(self)


def allocate_groups(table, budget_bytes, *, fixed_bytes=8, max_states=100000):
    """Minimize sum of isolated errors with exact integer tensor byte costs.

    fixed_bytes includes the terminal int64 offset and any floating bias.
    Each option includes codes, scale, bit width and starting offset. Archive
    headers/JSON and transient memory are outside this persistent tensor budget.
    Pareto pruning is exact for this additive proxy, not for end-to-end quality.
    """
    if any(type(value) is not int for value in (budget_bytes, fixed_bytes, max_states)):
        raise ValueError("budgets must be integers")
    if not table or fixed_bytes < 0 or budget_bytes < fixed_bytes or max_states < 1:
        raise ValueError("invalid allocation budget or empty table")
    for index, group in enumerate(table):
        if (
            group["group"] != index
            or type(group["start"]) is not int
            or type(group["end"]) is not int
            or group["end"] <= group["start"]
        ):
            raise ValueError("groups must be ordered, nonempty intervals")
        seen = set()
        for option in group["options"]:
            bits, cost, error, clip = (
                option["bits"],
                option["bytes"],
                option["error"],
                option.get("clip", 1.0),
            )
            if (
                bits in seen
                or type(cost) is not int
                or cost != group_storage_bytes(group["end"] - group["start"], bits)
            ):
                raise ValueError("duplicate width or incorrect group byte cost")
            seen.add(bits)
            if (
                not math.isfinite(error)
                or error < 0
                or not math.isfinite(clip)
                or not 0 < clip <= 1
            ):
                raise ValueError("invalid candidate error or clipping multiplier")
        if not seen:
            raise ValueError("every group requires a candidate")
    minimum = fixed_bytes + sum(
        min(option["bytes"] for option in group["options"]) for group in table
    )
    if minimum > budget_bytes:
        raise ValueError(f"budget below minimum representable storage ({minimum} bytes)")
    states = {fixed_bytes: (0.0, ())}
    peak = 1
    for group in table:
        candidates = {}
        for cost, (error, choices) in states.items():
            for option in group["options"]:
                new_cost = cost + option["bytes"]
                if new_cost > budget_bytes:
                    continue
                candidate = (
                    error + option["error"],
                    choices + ((option["bits"], option.get("clip", 1.0)),),
                )
                if new_cost not in candidates or candidate < candidates[new_cost]:
                    candidates[new_cost] = candidate
        states, best_error = {}, math.inf
        for cost in sorted(candidates):
            error, choices = candidates[cost]
            if error < best_error:
                states[cost] = (error, choices)
                best_error = error
        peak = max(peak, len(states))
        if len(states) > max_states:
            raise AllocationBudgetExceeded(f"exact Pareto frontier exceeds {max_states} states")
    cost, (error, choices) = min(states.items(), key=lambda item: (item[1][0], item[0], item[1][1]))
    return GroupPlan(
        tuple(item[0] for item in choices),
        tuple(item[1] for item in choices),
        cost,
        budget_bytes,
        error,
        peak,
    )
