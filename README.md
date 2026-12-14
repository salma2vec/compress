# compress

A workbench for measuring how activation-informed precision allocation changes model storage and held-out error.

The groupwise backend packs ordinary linear layers at 2, 4 or 8 bits per group. It calibrates clipping with input second moments, solves an exact byte-budget allocation for isolated output-error scores, and executes directly from packed groups on CPU. Budgets include scales, bit widths, offsets and bias. Portable safetensors archives validate layout and replay before evaluation.

A separate rowwise backend supports FP16, INT8, NF4 and untied INT8 embeddings. The simulation path retains floating weights for compatibility experiments. These paths have different storage and execution contracts.

## Run

Python 3.11+ / PyTorch 2.13+.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m benchmarks.groupwise
python -m benchmarks.offline --seed 42 --steps 100 --output results/offline.json
```

The groupwise study uses no downloaded models or datasets. It records independent calibration/evaluation panels, exact-storage shuffled controls, all allocation candidates, archive replay and raw timings.

## Evidence

Across three fixed synthetic layer seeds, allocated and uniform4 models each use 1,928 tensor bytes versus 8,256 FP32. Allocation improves IID error but fails badly when activation energy shifts. CPU group loops are slower than dense FP32. Read the [complete results](docs/groupwise-results.md) and [method/storage contract](docs/groupwise-method.md); 178 tests cover the full workbench.

Earlier [Pythia INT8 embedding validation](docs/int8-embedding-results.md), [second-domain checks](docs/int8-embedding-second-corpus-results.md), and the [negative sensitivity-allocation result](docs/sensitivity-allocation-results.md) remain available. Those results use the rowwise backend and do not establish groupwise language-model quality.

Ordinary untied linear calls are supported; custom weight access, tied storage and fused projections require adapters. No fused low-bit kernel, SOTA result or general speedup is claimed. [SliM-LLM, ICML 2025](https://proceedings.mlr.press/v267/huang25aa.html) informs the groupwise research direction. [Apache-2.0 license](LICENSE).
