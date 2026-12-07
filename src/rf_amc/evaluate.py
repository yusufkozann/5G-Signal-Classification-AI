"""Leak-free evaluation utilities operating strictly on the held-out test split."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import tensorflow as tf

from rf_amc.config import load_config
from rf_amc.data import DatasetSplits, load_radioml2016, prepare_dataset_splits
from rf_amc.synthetic import generate_synthetic_iq_dataset
from rf_amc.visualize import plot_accuracy_vs_snr, plot_confusion_matrix


@dataclass(frozen=True)
class EvaluationReport:
    overall_accuracy: float
    macro_f1: float
    accuracy_by_snr: Dict[int, float]
    confusion_overall: np.ndarray
    confusion_by_snr: Dict[int, np.ndarray]
    classes: List[str]

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "overall_accuracy": round(float(self.overall_accuracy), 6),
            "macro_f1": round(float(self.macro_f1), 6),
            "accuracy_by_snr": {str(k): round(float(v), 6) for k, v in self.accuracy_by_snr.items()},
            "classes": list(self.classes),
        }


def evaluate_on_test_split(
    model: tf.keras.Model,
    splits: DatasetSplits,
    cm_snrs: List[int] | None = None,
    batch_size: int = 512,
) -> EvaluationReport:
    """Evaluate a trained model strictly on splits.X_test / splits.y_test / splits.snr_test.

    Guarantees zero data leakage from training or validation partitions.
    """
    probs = model.predict(splits.X_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = splits.y_test

    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    label_ids = list(range(len(splits.classes)))
    cm_overall = confusion_matrix(y_true, y_pred, labels=label_ids)

    acc_by_snr: Dict[int, float] = {}
    for snr in splits.snrs_unique:
        mask = splits.snr_test == snr
        if not np.any(mask):
            continue
        acc_by_snr[int(snr)] = float(np.mean(y_pred[mask] == y_true[mask]))

    target_snrs = cm_snrs if cm_snrs is not None else [splits.snrs_unique[-1]]
    cm_by_snr: Dict[int, np.ndarray] = {}
    for snr in target_snrs:
        mask = splits.snr_test == snr
        if np.any(mask):
            cm_by_snr[int(snr)] = confusion_matrix(y_true[mask], y_pred[mask], labels=label_ids)

    return EvaluationReport(
        overall_accuracy=overall_acc,
        macro_f1=macro_f1,
        accuracy_by_snr=acc_by_snr,
        confusion_overall=cm_overall,
        confusion_by_snr=cm_by_snr,
        classes=list(splits.classes),
    )


def save_evaluation_artifacts(report: EvaluationReport, output_dir: str | Path) -> None:
    """Persist JSON metrics and matplotlib diagnostic figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "test_metrics.json"
    metrics_path.write_text(json.dumps(report.to_summary_dict(), indent=2), encoding="utf-8")

    plot_accuracy_vs_snr(
        report.accuracy_by_snr,
        save_path=out / "accuracy_vs_snr_test.png",
    )
    plot_confusion_matrix(
        report.confusion_overall,
        classes=report.classes,
        title="Held-Out Test Confusion Matrix (All SNRs)",
        save_path=out / "confusion_matrix_overall_test.png",
    )
    for snr, cm in report.confusion_by_snr.items():
        plot_confusion_matrix(
            cm,
            classes=report.classes,
            title=f"Held-Out Test Confusion Matrix (SNR = {snr} dB)",
            save_path=out / f"confusion_matrix_snr_{snr}db_test.png",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained RF AMC model on the held-out test split.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--model", type=str, required=True, help="Path to saved .keras model file.")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset pickle path.")
    parser.add_argument("--synthetic", action="store_true", help="Evaluate against synthetic test split.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if Path(args.config).is_file() else None)
    output_dir = Path(args.output_dir or cfg.output.dir)

    if args.synthetic:
        raw_dict = generate_synthetic_iq_dataset(random_seed=cfg.dataset.random_seed)
    else:
        raw_dict = load_radioml2016(args.dataset or cfg.dataset.path)

    splits = prepare_dataset_splits(
        raw_dict=raw_dict,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        normalize=cfg.dataset.normalize,
        random_seed=cfg.dataset.random_seed,
    )

    model = tf.keras.models.load_model(args.model)
    report = evaluate_on_test_split(
        model=model,
        splits=splits,
        cm_snrs=cfg.output.confusion_matrix_snrs,
        batch_size=cfg.training.batch_size,
    )
    save_evaluation_artifacts(report, output_dir)

    print(f"Held-out test accuracy: {report.overall_accuracy * 100:.2f}%")
    print(f"Held-out test macro-F1: {report.macro_f1:.4f}")
    for snr, acc in sorted(report.accuracy_by_snr.items()):
        print(f"  SNR {snr:>4d} dB -> {acc * 100:6.2f}%")


if __name__ == "__main__":
    main()
