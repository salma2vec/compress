import json

from benchmarks.groupwise import main


def test_fixed_protocol_retains_all_controls_and_replay_results(tmp_path):
    main(
        [
            "--seeds",
            "7",
            "--calibration-examples",
            "8",
            "--evaluation-examples",
            "8",
            "--output",
            str(tmp_path),
        ]
    )
    report = json.loads((tmp_path / "seed-7.json").read_text())
    assert len(report["methods"]) == 7
    assert len(report["panels"]) == 3
    used = report["methods"]["allocated"]["archive"]["tensor_bytes"]
    assert used <= report["methods"]["uniform_4"]["archive"]["tensor_bytes"]
    for name, method in report["methods"].items():
        assert method["reload_max_abs_error"] == 0
        if name.startswith("shuffled"):
            assert method["archive"]["tensor_bytes"] == used
        assert len(method["inference_seconds_raw"]) == 3
        assert all(len(panel["per_example_mse"]) == 8 for panel in method["panels"].values())
    assert (
        len(
            {
                report["calibration"]["sha256"],
                *(panel["sha256"] for panel in report["panels"].values()),
            }
        )
        == 4
    )
