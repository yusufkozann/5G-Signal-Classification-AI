"""Training CLI entry point for RF Automatic Modulation Classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from rf_amc.config import ExperimentConfig, load_config
from rf_amc.data import load_radioml2016, prepare_dataset_splits
from rf_amc.evaluate import evaluate_on_test_split, save_evaluation_artifacts
from rf_amc.models import build_model
from rf_amc.synthetic import generate_synthetic_iq_dataset
from rf_amc.visualize import plot_iq_frame, plot_training_history


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def run_training(
    cfg: ExperimentConfig,
    dataset_override: str | None = None,
    use_synthetic: bool = False,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    architecture_override: str | None = None,
    output_dir_override: str | None = None,
    synthetic_samples_per_cell: int = 120,
) -> dict:
    """Execute end-to-end stratified split, training, checkpointing, and held-out test evaluation."""
    set_global_seed(cfg.dataset.random_seed)

    output_dir = Path(output_dir_override or cfg.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if use_synthetic:
        raw_dict = generate_synthetic_iq_dataset(
            samples_per_cell=synthetic_samples_per_cell,
            random_seed=cfg.dataset.random_seed,
        )
        source_label = "synthetic_awgn_baseband"
    else:
        raw_dict = load_radioml2016(dataset_override or cfg.dataset.path)
        source_label = str(dataset_override or cfg.dataset.path)

    splits = prepare_dataset_splits(
        raw_dict=raw_dict,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        normalize=cfg.dataset.normalize,
        random_seed=cfg.dataset.random_seed,
    )

    arch = architecture_override or cfg.model.architecture
    epochs = epochs_override if epochs_override is not None else cfg.training.epochs
    batch_size = batch_size_override if batch_size_override is not None else cfg.training.batch_size
    frame_length = splits.X_train.shape[2]

    model = build_model(
        architecture=arch,
        num_classes=len(splits.classes),
        frame_length=frame_length,
        dropout_rate=cfg.model.dropout_rate,
        dense_units=cfg.model.dense_units,
        learning_rate=cfg.training.learning_rate,
    )

    model_path = output_dir / cfg.output.model_filename
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.training.early_stopping_patience,
            restore_best_weights=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.training.reduce_lr_factor,
            patience=cfg.training.reduce_lr_patience,
            min_lr=cfg.training.min_lr,
            verbose=0,
        ),
    ]

    history = model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_val, splits.y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_history(history.history, save_path=output_dir / "training_history.png")

    highest_snr = splits.snrs_unique[-1]
    sample_idx = int(np.where(splits.snr_test == highest_snr)[0][0])
    plot_iq_frame(
        splits.X_test[sample_idx],
        modulation=splits.classes[int(splits.y_test[sample_idx])],
        snr_db=highest_snr,
        save_path=output_dir / "sample_iq_constellation.png",
    )

    report = evaluate_on_test_split(
        model=model,
        splits=splits,
        cm_snrs=cfg.output.confusion_matrix_snrs,
        batch_size=batch_size,
    )
    save_evaluation_artifacts(report, output_dir)

    summary = {
        "source": source_label,
        "architecture": arch,
        "train_samples": int(len(splits.y_train)),
        "val_samples": int(len(splits.y_val)),
        "test_samples": int(len(splits.y_test)),
        "epochs_completed": len(history.history.get("loss", [])),
        "metrics": report.to_summary_dict(),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate RF AMC CNN models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to RML2016.10a_dict.pkl.")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic AWGN I/Q data (demo/smoke test).")
    parser.add_argument("--synthetic-samples", type=int, default=120, help="Samples per (mod, snr) cell in synthetic mode.")
    parser.add_argument("--arch", type=str, choices=["iq_conv1d", "iq_conv2d"], default=None, help="Model architecture.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if Path(args.config).is_file() else None)
    summary = run_training(
        cfg=cfg,
        dataset_override=args.dataset,
        use_synthetic=args.synthetic,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        architecture_override=args.arch,
        output_dir_override=args.output_dir,
        synthetic_samples_per_cell=args.synthetic_samples,
    )
    metrics = summary["metrics"]
    print(f"\nCompleted run ({summary['architecture']} on {summary['source']})")
    print(f"Held-out Test Accuracy: {metrics['overall_accuracy'] * 100:.2f}% | Macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
