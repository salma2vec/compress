"""Fixed synthetic layer study with held-out shifts and exact-storage controls."""

import argparse
import hashlib
import json
import platform
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

from compress.compression.group_allocation import GroupPlan, allocate_groups
from compress.compression.group_calibration import GroupCalibration, candidate_table
from compress.compression.group_checkpoint import load_groupwise, save_groupwise
from compress.compression.group_controls import output_errors, paired_error_summary, shuffle_plan
from compress.compression.groupwise import GroupwiseLinear


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().double().contiguous().numpy().tobytes()).hexdigest()


def draw(count, features, seed, kind):
    generator = torch.Generator().manual_seed(seed)
    scales = torch.logspace(-1, 1, features)
    if kind == "reversed_energy":
        scales = scales.flip(0)
    values = torch.randn(count, features, generator=generator)
    if kind == "correlated":
        values = 0.25 * values + torch.randn(count, 1, generator=generator)
    elif kind not in ("iid", "reversed_energy"):
        raise ValueError("unknown fixed data panel")
    return values * scales


def uniform(table, width, fixed):
    choices = [
        next(option for option in row["options"] if option["bits"] == width) for row in table
    ]
    cost = fixed + sum(option["bytes"] for option in choices)
    return GroupPlan(
        tuple([width] * len(table)),
        tuple(option["clip"] for option in choices),
        cost,
        cost,
        sum(option["error"] for option in choices),
        0,
    )


def run_seed(seed, *, calibration_examples=128, evaluation_examples=256):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    layer = torch.nn.Linear(128, 16).eval()
    calibration_seed = seed + 1000
    calibration_x = draw(calibration_examples, 128, calibration_seed, "iid")
    calibration = GroupCalibration(128, 32).update(calibration_x)
    table = candidate_table(layer, calibration, clips=(1.0, 0.9, 0.8))
    fixed = 8 + layer.bias.numel() * layer.bias.element_size()
    plans = {f"uniform_{width}": uniform(table, width, fixed) for width in (2, 4, 8)}
    plan = allocate_groups(table, plans["uniform_4"].tensor_bytes, fixed_bytes=fixed)
    plans["allocated"] = plan
    for control in (101, 102, 103):
        plans[f"shuffled_{control}"] = shuffle_plan(table, plan, seed=control)
    panels = {
        kind: draw(evaluation_examples, 128, seed + 2000 + index, kind)
        for index, kind in enumerate(("iid", "reversed_energy", "correlated"))
    }
    assert all(digest(data) != calibration.provenance()["sha256"] for data in panels.values())
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        for name, candidate in plans.items():
            packed = GroupwiseLinear(layer, 32, candidate.bits, clips=candidate.clips)
            if packed.tensor_bytes() != candidate.tensor_bytes:
                raise RuntimeError("realized storage disagrees with allocation")
            archive = save_groupwise(packed, Path(directory) / f"{name}.safetensors")
            restored = load_groupwise(Path(directory) / f"{name}.safetensors")
            errors = {kind: output_errors(layer, restored, data) for kind, data in panels.items()}
            with torch.inference_mode():
                expected = packed(panels["iid"])
                reload_error = float((expected - restored(panels["iid"])).abs().max())
                restored(panels["iid"])
                timings = []
                for _ in range(3):
                    start = time.perf_counter()
                    restored(panels["iid"])
                    timings.append(time.perf_counter() - start)
            if reload_error != 0:
                raise RuntimeError("checkpoint replay changed inference")
            results[name] = {
                "plan": candidate.to_dict(),
                "bit_counts": dict(Counter(candidate.bits)),
                "archive": archive,
                "reload_max_abs_error": reload_error,
                "inference_seconds_raw": timings,
                "panels": {
                    kind: {"mse": paired_error_summary(values), "per_example_mse": values.tolist()}
                    for kind, values in errors.items()
                },
            }
    with torch.inference_mode():
        layer(panels["iid"])
        baseline_timing = []
        for _ in range(3):
            start = time.perf_counter()
            layer(panels["iid"])
            baseline_timing.append(time.perf_counter() - start)
    contrasts = {}
    for name in ("uniform_4", "shuffled_101", "shuffled_102", "shuffled_103"):
        if (
            name.startswith("shuffled")
            and results[name]["archive"]["tensor_bytes"]
            != results["allocated"]["archive"]["tensor_bytes"]
        ):
            raise RuntimeError("matched-storage control changed bytes")
        contrasts[name] = {
            kind: paired_error_summary(
                torch.tensor(
                    results["allocated"]["panels"][kind]["per_example_mse"], dtype=torch.float64
                )
                - torch.tensor(
                    results[name]["panels"][kind]["per_example_mse"], dtype=torch.float64
                )
            )
            for kind in panels
        }
    return {
        "schema_version": 1,
        "seed": seed,
        "model": {
            "in_features": 128,
            "out_features": 16,
            "group_size": 32,
            "weight_sha256": digest(layer.weight),
            "bias_sha256": digest(layer.bias),
            "float_tensor_bytes": sum(p.numel() * p.element_size() for p in layer.parameters()),
        },
        "calibration": {
            "seed": calibration_seed,
            **calibration.provenance(),
            "candidate_table": table,
        },
        "panels": {
            kind: {
                "seed": seed + 2000 + index,
                "examples": evaluation_examples,
                "sha256": digest(data),
            }
            for index, (kind, data) in enumerate(panels.items())
        },
        "methods": results,
        "allocated_minus_control_mse": contrasts,
        "float_inference_seconds_raw": baseline_timing,
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": version("numpy"),
            "safetensors": version("safetensors"),
            "threads": 1,
            "device": "cpu",
        },
        "scope": "Random linear layer, synthetic activation distributions. No pretrained-model accuracy claim. Uniform4 shares the budget ceiling; shuffled controls match exact used bytes. CPU group loops are reference execution, not a fused kernel.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--calibration-examples", type=int, default=128)
    parser.add_argument("--evaluation-examples", type=int, default=256)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/groupwise-reference")
    )
    args = parser.parse_args(argv)
    if (
        len(set(args.seeds)) != len(args.seeds)
        or min(args.seeds) < 0
        or min(args.calibration_examples, args.evaluation_examples) < 2
    ):
        parser.error("use unique nonnegative seeds and at least two examples in each split")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in args.seeds:
        report = run_seed(
            seed,
            calibration_examples=args.calibration_examples,
            evaluation_examples=args.evaluation_examples,
        )
        (args.output / f"seed-{seed}.json").write_text(
            json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
        )
        summaries.append(
            {
                "seed": seed,
                "float_tensor_bytes": report["model"]["float_tensor_bytes"],
                "methods": {
                    name: {
                        "tensor_bytes": row["archive"]["tensor_bytes"],
                        "archive_bytes": row["archive"]["archive_bytes"],
                        "panel_mse": {
                            kind: panel["mse"]["mean"] for kind, panel in row["panels"].items()
                        },
                    }
                    for name, row in report["methods"].items()
                },
            }
        )
    (args.output / "summary.json").write_text(
        json.dumps(
            {"runs": summaries, "selection": "fixed seeds; every outcome retained"}, indent=2
        )
        + "\n"
    )
    print(json.dumps({"output": str(args.output), "seeds": args.seeds}))


if __name__ == "__main__":
    main()
