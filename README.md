# Compress

Compress measures the storage and quality tradeoffs of weight-only transformer quantization. It implements portable FP16 / INT8 / NF4 linear weights, optional rowwise INT8 input embeddings, and validated safetensors save/load. A separate fake-quantization path supports experiments on ordinary floating-point parameters.

The evaluation tools compare precision choices at matched storage budgets, separate calibration from evaluation data and retain source hashes, target counts and correctness checks. Activation-based precision allocation is tested against uniform and shuffled controls.

## Run

Requires Python 3.11+. The offline benchmark trains a small causal-attention model on a synthetic task; it needs no downloaded model or GPU.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m benchmarks.offline --seed 42 --steps 100 --output results/offline.json
```

## Measured result

On a fresh local panel of 3,098 predicted tokens, packed Pythia-70M linear weights + input embeddings used **71,062,592 persistent tensor bytes, 74.77% below FP32**. Perplexity was **89.3730 versus 88.0887** for FP32, within the frozen 1.05× limit. Saved and reloaded checkpoints reproduced the checked CPU logits exactly. [Protocol, metrics and artifact hashes](docs/int8-embedding-results.md).

This result establishes a stored-size / sampled-quality tradeoff for one small model and panel. Weights are reconstructed for ordinary PyTorch operations; inference speed and peak-memory improvements are not established. Tied or custom embedding architectures need separate adapters.

The [allocation study](docs/sensitivity-allocation-results.md) did not validate the activation-based heuristic. Packing and allocation are separate results. CI runs CPU tests and builds the package.

[Methodology and related work](docs/methodology.md) / [Apache-2.0 license](LICENSE).
