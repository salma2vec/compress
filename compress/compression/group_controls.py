"""Equal-storage controls and held-out output-error measurements."""

import math
from collections import defaultdict

import torch

from .group_allocation import GroupPlan


def shuffle_plan(table, plan, *, seed):
    """Shuffle bit widths only within equal-length groups, preserving exact bytes.

    Each destination uses its own calibration-selected clip for the assigned
    width. This isolates precision placement, not the benefit of clipping.
    """
    if type(seed) is not int or seed < 0 or len(table) != len(plan.bits):
        raise ValueError("invalid shuffle seed or plan length")
    groups = defaultdict(list)
    for index, row in enumerate(table):
        groups[row["end"] - row["start"]].append(index)
    bits = list(plan.bits)
    generator = torch.Generator().manual_seed(seed)
    for indices in groups.values():
        donor = torch.randperm(len(indices), generator=generator).tolist()
        for target, source in enumerate(donor):
            bits[indices[target]] = plan.bits[indices[source]]
    source_options, target_options = [], []
    for row, before, after in zip(table, plan.bits, bits):
        options = {option["bits"]: option for option in row["options"]}
        if before not in options or after not in options:
            raise ValueError("shuffle assigned an unavailable precision")
        source_options.append(options[before])
        target_options.append(options[after])
    if sum(option["bytes"] for option in source_options) != sum(
        option["bytes"] for option in target_options
    ):
        raise RuntimeError("same-length shuffle changed the storage budget")
    return GroupPlan(
        tuple(bits),
        tuple(option["clip"] for option in target_options),
        plan.tensor_bytes,
        plan.budget_bytes,
        sum(option["error"] for option in target_options),
        0,
    )


@torch.inference_mode()
def output_errors(reference, candidate, inputs):
    """Mean squared output error per independent leading-axis example."""
    if inputs.ndim < 2 or inputs.shape[0] < 2:
        raise ValueError("need at least two independently sampled examples")
    expected, actual = reference(inputs), candidate(inputs)
    if (
        expected.shape != actual.shape
        or not bool(torch.isfinite(actual).all())
        or not bool(torch.isfinite(expected).all())
    ):
        raise ValueError("output shapes must agree and values must be finite")
    return (actual.double() - expected.double()).square().reshape(inputs.shape[0], -1).mean(1)


def paired_error_summary(values):
    values = torch.as_tensor(values).detach().cpu().double()
    if values.ndim != 1 or values.numel() < 2 or not bool(torch.isfinite(values).all()):
        raise ValueError("expected finite per-example error contrasts")
    mean = float(values.mean())
    sem = float(values.std(unbiased=True) / math.sqrt(values.numel()))
    return {
        "mean": mean,
        "n": values.numel(),
        "sem": sem,
        "ci95_normal": [mean - 1.96 * sem, mean + 1.96 * sem],
        "scope": "paired example variation; not model-seed uncertainty or multiplicity-adjusted inference",
    }
