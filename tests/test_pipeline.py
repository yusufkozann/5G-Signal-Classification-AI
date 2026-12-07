"""End-to-end smoke test verifying training, checkpointing, and held-out test evaluation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from rf_amc.config import load_config
from rf_amc.data import prepare_dataset_splits
from rf_amc.evaluate import evaluate_on_test_split
from rf_amc.models import build_iq_conv1d
from rf_amc.synthetic import generate_synthetic_iq_dataset
from rf_amc.train import run_training


def test_end_to_end_synthetic_training_and_artifacts(tmp_path: Path):
    """Run a fast synthetic pipeline end-to-end and verify artifacts and held-out metrics."""
    cfg = load_config("configs/default.yaml")
    summary = run_training(
        cfg=cfg,
        use_synthetic=True,
        epochs_override=2,
        batch_size_override=32,
        architecture_override="iq_conv1d",
        output_dir_override=str(tmp_path),
        synthetic_samples_per_cell=25,
    )

    assert (tmp_path / cfg.output.model_filename).is_file()
    assert (tmp_path / "test_metrics.json").is_file()
    assert (tmp_path / "run_summary.json").is_file()
    assert (tmp_path / "accuracy_vs_snr_test.png").is_file()
    assert (tmp_path / "confusion_matrix_overall_test.png").is_file()
    assert (tmp_path / "training_history.png").is_file()
    assert summary["train_samples"] > summary["val_samples"] > 0
    assert summary["test_samples"] > 0


def test_evaluation_uses_strictly_test_split_counts():
    """Confusion matrix total sample count must match len(splits.y_test), never the full dataset."""
    raw = generate_synthetic_iq_dataset(
        mods=("BPSK", "QPSK", "8PSK"),
        snrs=(0, 12),
        samples_per_cell=30,
        random_seed=11,
    )
    splits = prepare_dataset_splits(raw, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_seed=11)
    model = build_iq_conv1d(num_classes=len(splits.classes), frame_length=128)

    report = evaluate_on_test_split(model, splits, cm_snrs=[12])
    assert int(np.sum(report.confusion_overall)) == len(splits.y_test)
    assert int(np.sum(report.confusion_by_snr[12])) == int(np.sum(splits.snr_test == 12))
