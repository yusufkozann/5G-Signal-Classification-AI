# RF Signal Modulation Classification with Deep Learning (AMC)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Modular deep learning pipeline for **Automatic Modulation Classification (AMC)** directly from raw baseband In-Phase/Quadrature (**I/Q**) radio-frequency signals, designed for **RadioML 2016.10a** and cognitive radio / 5G–6G spectrum sensing workflows.

> **Scope Clarification:** Although the repository retains its original URL (`5G-Signal-Classification-AI`), the primary benchmark dataset is **DeepSig RadioML 2016.10a** (11 synthetic GNU Radio analog and digital modulation classes across −20 dB to +18 dB SNR), rather than 5G NR OFDM physical-layer waveforms. AMC is a core building block for cognitive radio and dynamic spectrum sensing in 5G/6G networks.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw I/Q Frames<br/>(N, 2, 128)"] --> B["Per-Frame Complex<br/>RMS Normalization<br/>(Phase Preserving)"]
    B --> C["Stratified 3-Way Split<br/>by (Modulation, SNR)<br/>70% Train / 15% Val / 15% Test"]
    C --> D["Phase-Preserving CNN<br/>iq_conv1d: Permute(2,1) -> Conv1D<br/>iq_conv2d: (2,128,1) -> I/Q Fusion"]
    D --> E["Held-Out Test Evaluation<br/>Per-SNR Accuracy, Macro-F1,<br/>Confusion Matrices"]
```

### Key Signal Processing & ML Engineering Design

1. **Phase-Preserving I/Q Tensor Layout (`src/rf_amc/models.py`)**
   - RadioML frames have shape `(2, 128)` where axis 0 holds `[I, Q]` and axis 1 holds discrete time samples `t = 0..127`.
   - `iq_conv1d` uses an explicit `Permute((2, 1))` layer to transpose `(2, 128) -> (128, 2)`, ensuring every temporal index `t` pairs simultaneous `[I(t), Q(t)]` samples rather than interleaving same-channel values (a common pitfall with naive `Reshape`).
   - `iq_conv2d` preserves `(2, 128, 1)` and applies temporal `(1, 7)` filtering followed by a cross-channel `(2, 5)` I/Q fusion convolution.
2. **Constellation-Preserving Normalization (`src/rf_amc/data.py`)**
   - Each frame is scaled by its joint complex RMS energy `sqrt(mean(I^2 + Q^2) + eps)`, preserving relative I/Q amplitude and instantaneous phase `atan2(Q, I)`.
3. **Leak-Free Stratified Evaluation (`src/rf_amc/evaluate.py`)**
   - Splits are stratified on the composite key `(modulation, snr)` into strictly disjoint `train`, `val`, and `test` partitions.
   - `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` monitor `val_loss` on `val` only; all reported Accuracy-vs-SNR curves, Macro-F1 scores, and per-SNR confusion matrices are computed exclusively on the untouched `test` split.

![Sample QAM16 I/Q Waveform](docs/figures/sample_iq_qam16.png)

---

## Repository Layout

```text
5G-Signal-Classification-AI/
├── configs/default.yaml         # Experiment hyperparameters and split ratios
├── docs/figures/                # Sample RadioML2016.10a QAM16 I/Q waveform
├── notebooks/amc_analysis.ipynb # Clean interactive exploration notebook
├── src/rf_amc/
│   ├── config.py                # Typed YAML configuration loader & validator
│   ├── data.py                  # RadioML2016.10a loader, RMS normalization, stratified split
│   ├── synthetic.py             # Deterministic synthetic AWGN I/Q generator for tests/demos
│   ├── models.py                # Phase-preserving iq_conv1d and iq_conv2d architectures
│   ├── train.py                 # CLI training & artifact generation entry point
│   ├── evaluate.py              # Leak-free held-out test evaluation CLI
│   └── visualize.py             # Waveform, constellation, SNR curve & confusion matrix plots
├── tests/                       # Automated unit & end-to-end pytest suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/yusufkozann/5G-Signal-Classification-AI.git
cd 5G-Signal-Classification-AI
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Run Automated Tests (No External Dataset Required)

```bash
pytest
```

The test suite verifies I/Q phase-pairing invariance, complex RMS normalization, zero train/val/test index overlap, model forward passes for both architectures, and an end-to-end synthetic training/evaluation run.

### 3. Train & Evaluate on RadioML 2016.10a

1. Download **`RML2016.10a_dict.pkl`** from DeepSig ([RadioML Datasets](https://www.deepsig.ai/datasets/)) and place it at `data/raw/RML2016.10a_dict.pkl` *(not committed to Git due to dataset size and external licensing)*.
2. Run training and held-out test evaluation:

```bash
python -m rf_amc.train --config configs/default.yaml --dataset data/raw/RML2016.10a_dict.pkl
```

To compare the 2D cross-channel fusion CNN:

```bash
python -m rf_amc.train --config configs/default.yaml --dataset data/raw/RML2016.10a_dict.pkl --arch iq_conv2d --output-dir outputs/conv2d
```

To evaluate a saved checkpoint independently on the held-out test split:

```bash
python -m rf_amc.evaluate --config configs/default.yaml --model outputs/best_amc_model.keras --dataset data/raw/RML2016.10a_dict.pkl
```

### 4. Offline Smoke-Test Mode (Synthetic AWGN Baseband)

To verify the full training, checkpointing, and plotting pipeline without downloading the 600 MB RadioML archive:

```bash
python -m rf_amc.train --synthetic --epochs 10 --batch-size 128 --output-dir outputs/synthetic_demo
```

*(Note: Synthetic AWGN baseband signals are intended strictly for pipeline verification and unit testing, not as a replacement for RadioML 2016.10a benchmarks.)*

---

## Engineering Refactor Notes (v1/v2 → v2.0 Modular Pipeline)

During a full code audit of the initial prototype, two methodological defects were identified and corrected in this release:
- **Fixed I/Q Axis Corruption:** Replaced `Reshape((1, 128, 2))` on `(2, 128)` input tensors (which interleaved same-channel samples) with explicit `Permute((2, 1))` transposition (`iq_conv1d`) and shape-preserving `(2, 128, 1)` 2D fusion (`iq_conv2d`), covered by regression tests in `tests/test_models.py`.
- **Eliminated Evaluation Leakage:** Replaced full-dictionary SNR evaluation (`xd[(mod, snr)]`, which included training samples) and validation/test reuse with a strictly disjoint, `(modulation, SNR)`-stratified 3-way split, covered by `tests/test_data.py` and `tests/test_pipeline.py`.

Because RadioML 2016.10a (`RML2016.10a_dict.pkl`) is excluded from version control, legacy pre-refactor plots and binary weights were removed; run `python -m rf_amc.train` with the dataset to generate verified leak-free metrics (`outputs/test_metrics.json`, `outputs/accuracy_vs_snr_test.png`, and per-SNR confusion matrices).

---

## Dataset Attribution

> T. J. O'Shea and N. West, *"Radio Machine Learning Dataset Generation with GNU Radio,"* Proceedings of the GNU Radio Conference, vol. 1, no. 1, 2016.

---

## License

Licensed under the [MIT License](LICENSE).
