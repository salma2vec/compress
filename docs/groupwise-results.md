# Fixed groupwise quantization results

Three predetermined random linear-layer seeds (17, 29, 43). Each layer maps 128 inputs to 16 outputs; groups contain 32 weights. Calibration uses 128 synthetic anisotropic Gaussian examples. Each of three held-out panels uses 256 fresh examples. All seven methods, all seeds and all panels are retained. This is a storage/calibration engineering study, not a pretrained-model benchmark.

| Seed | IID uniform4 / allocated MSE | Reversed-energy uniform4 / allocated MSE | Correlated uniform4 / allocated MSE |
| --- | ---: | ---: | ---: |
| 17 | 0.017776 / 0.006165 | 0.016855 / 0.452142 | 0.019124 / 0.002386 |
| 29 | 0.016961 / 0.006108 | 0.018420 / 0.492380 | 0.014957 / 0.011266 |
| 43 | 0.016367 / 0.006343 | 0.017065 / 0.462459 | 0.012545 / 0.004351 |

Every allocated, uniform4 and shuffled model uses exactly **1,928 persistent tensor bytes** (including scales, widths, offsets and bias), versus 8,256 FP32 bytes. The packed archives use 2,432 bytes. Three allocation shuffles per seed preserve the exact used-byte count. Uniform2 and uniform8 use different budgets (1,416 and 2,952 tensor bytes) and are retained as quality/storage context.

The allocated plans improve IID output MSE in all three seeds. Reversing the input energy profile causes a severe regression against uniform4 in every seed. Correlated-input results vary across seeds. The failure demonstrates dependence on the calibration distribution and does not disappear because the additive allocation proxy was optimized exactly.

Each example contributes mean squared error across 16 output channels. Paired allocated-minus-control intervals use the same held-out examples; they are descriptive normal intervals and exclude layer-seed variability and multiplicity. Raw reports contain every example error, candidate clipping error, plan, seed, data hash, weight hash and archive hash. All save/load replay checks had zero output difference.

The reference uses ordinary CPU group loops. Median allocated forward times per run were 5.654 ms, 8.461 ms, 7.393 ms. Dense FP32 medians were 0.025 ms, 0.027 ms, 0.030 ms. Three timed calls follow one warmup; these are local observations, not a calibrated hardware performance study. The packed implementation is substantially slower here and has no measured peak-memory claim.

Recorded environment: python 3.12.16, torch 2.15.0+cpu, numpy 2.5.5, safetensors 0.8.0, threads 1, device cpu.

Reproduce with `python -m benchmarks.groupwise`. [Protocol and equations](groupwise-method.md) / [Complete summary](../benchmarks/results/groupwise-reference/summary.json). Historical rowwise Pythia experiments use a different backend and do not validate this groupwise path.
