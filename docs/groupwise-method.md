# Groupwise storage and calibration contract

This extension asks whether measured local output error improves precision
allocation under a fixed, realized storage budget. It is a CPU reference
implementation with portable packed tensors, exact allocation for a specified
surrogate, and retained failures under distribution shift.

## Representation

Each output row is partitioned into contiguous input groups. A group stores
2-, 4- or 8-bit symmetric integer codes, one float32 scale, a uint8 bit width
and an int64 starting offset. The final offset and unchanged floating bias are
shared layer costs. For group length m and width b, its cost is
`ceil(m*b/8) + 13` bytes. The layer adds 8 bytes for the terminal offset plus
the bias tensor bytes. Odd group tails use zero padding bits, which the loader
checks. The all-ones code is reserved because symmetric quantization uses
`[-(2^(b-1)-1), +(2^(b-1)-1)]`.

This budget includes every persistent packed tensor. It excludes archive
headers/JSON, Python objects, allocator overhead, input/output activations and
working memory. Safetensors archive bytes are reported separately. For the
128-input/16-output reference layer with group size 32, uniform4 uses 1,024 code
bytes and 904 metadata/bias bytes, totaling 1,928 tensor bytes. The archive is
2,432 bytes; FP32 parameters use 8,256 bytes.

The CPU forward decodes and multiplies groups using ordinary PyTorch operations.
It does not keep a floating weight cache and does not use a fused integer kernel.
In inference mode, each group's floating decode is temporary. Autograd may retain
decoded values for input gradients. No peak-memory or throughput improvement is
claimed. The measured Python/group-loop implementation is slower than dense GEMM.

## Calibration and allocation

For group input X and weight error delta, the local score is
`delta.T @ E[X.T @ X] @ delta`, using sample-averaged, uncentered second moments.
This exactly represents that group's isolated squared output error in real
arithmetic. Each bit width searches a fixed clipping grid using calibration
data only. The chosen scale is rounded to its stored float32 representation
before codes and distortion are measured.

The allocator solves a multiple-choice knapsack by a Pareto-pruned dynamic
program with exact integer byte costs. It returns the minimum computed additive
score within the budget; equal scores favor lower cost and deterministic
choices. Exceeding the explicit state budget raises `AllocationBudgetExceeded`.
It returns no approximate plan or optimality claim after a search cutoff.

The additive objective omits cross-group error terms. Actual layer output error
is the squared sum of group contributions, so correlated activations, sequential
layer interactions and changes in the input distribution can invalidate the
allocation preference. An optimum of this proxy is not an optimum of model
quality. Uniform4 shares the requested ceiling; shuffled assignments match the
allocated model's exact used bytes. Shuffles occur only between equal-length
groups and use each destination's calibration-selected clip at its new width.

## API and integrity

```python
from compress.compression.group_calibration import GroupCalibration, candidate_table
from compress.compression.group_allocation import allocate_groups
from compress.compression.groupwise import GroupwiseLinear

cal = GroupCalibration(layer.in_features, 32).update(calibration_inputs)
table = candidate_table(layer, cal, clips=(1.0, 0.9, 0.8))
fixed = 8 + (0 if layer.bias is None else layer.bias.numel() * layer.bias.element_size())
plan = allocate_groups(table, budget_bytes, fixed_bytes=fixed)
packed = GroupwiseLinear(layer, 32, plan.bits, clips=plan.clips)
assert packed.tensor_bytes() == plan.tensor_bytes
```

`save_groupwise` / `load_groupwise` validate names, shapes, dtypes, finite positive
scales, offsets, reserved codes, tail padding and declared storage before creating
a module. Loading bounds archive size and constructs no Python model from pickle.
This is format integrity, not artifact authentication. `calibrate_model` cleans up
hooks and restores training flags on failure. `pack_groupwise_model` returns an
independent copy after all replacements pass preflight. Identity ties, shared
parameter storage, aliased modules, MultiheadAttention and custom direct `.weight`
access require architecture-specific adapters. Unselected layers remain floating
point and are outside each selected layer's budget.

## Research context and next tests

[SliM-LLM, ICML 2025](https://proceedings.mlr.press/v267/huang25aa.html), especially
[Sections 3.2/3.3 and Appendix B.2](https://arxiv.org/html/2405.14917v2), motivates
group granularity, calibration and executable mixed-bit storage. Its allocation,
salience weighting, GPTQ integration and CUDA kernels differ from this code.
No paper result is reproduced or borrowed. This project instead exposes a
small exact-budget baseline with covariance-weighted isolated-error scores.

Next useful work is representative pretrained-model evaluation, cross-group
error compensation and a hardware kernel with an explicit supported layout.
Those must retain equal-byte controls, independent calibration/quality panels,
archive replay, raw timing and distribution-shift results. They are not solved
by the present synthetic layer study.
