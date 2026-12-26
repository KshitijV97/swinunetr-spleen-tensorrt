# Finding the spleen in 3D CT scans, fast

**SwinUNETR spleen segmentation → ONNX → TensorRT FP16, benchmarked on an NVIDIA T4**

[![tests](https://github.com/kshitijv97/swinunetr-spleen-tensorrt/actions/workflows/tests.yml/badge.svg)](https://github.com/kshitijv97/swinunetr-spleen-tensorrt/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kshitijv97/swinunetr-spleen-tensorrt/blob/main/notebooks/colab_train_and_benchmark.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

An end-to-end, reproducible pipeline for **3D spleen segmentation** in contrast-enhanced CT: SwinUNETR trained from scratch with MONAI on MSD Task09 (41 volumes, 33 train / 8 val), exported to ONNX with a numerical parity check, compiled to a **TensorRT FP16** engine, and benchmarked against PyTorch FP32 and AMP on an NVIDIA T4.

![A real CT slice, the same slice with the spleen outlined, and a front view showing the spleen's 3D shape](docs/images/ct_spleen_example.png)

> **Not a medical device.** Research and education only — not for clinical decisions.

## Quickstart (local smoke test)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m src.train --smoke-test --synthetic
python -m src.export_onnx --smoke-test
python -m src.parity --smoke-test --synthetic --volumes 1
python -m src.benchmark --smoke-test --synthetic
```

## Full training & benchmark

Download data (~1.5 GB into `data/`), train (config default 150 epochs), export ONNX, run the parity gate, then benchmark:

```bash
python -m src.data --download
python -m src.train
python -m src.export_onnx
python -m src.parity --volumes 8
python -m src.benchmark
```

GPU notebooks for Colab and Kaggle are in `notebooks/`.

## Benchmark summary (T4, 20-epoch training run)

The model in the published numbers was trained for 20 epochs (under-trained: validation Dice ≈ 0.587), but latency and precision comparisons are valid:

| Backend | Mean latency / volume | Speed-up vs FP32 | Mean Dice |
|---|---:|---:|---:|
| PyTorch FP32 | 34476 ms | 1.00× | 0.5873 |
| PyTorch AMP | 14587 ms | 2.36× | 0.5874 |
| TensorRT FP16 | 6182 ms | 5.58× | 0.5873 |

## License

[Apache-2.0](LICENSE)
