"""Publication-ready diagnostic visualization utilities for RF AMC."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_iq_frame(
    iq_frame: np.ndarray,
    modulation: str,
    snr_db: int,
    save_path: str | Path | None = None,
) -> None:
    """Plot time-domain In-Phase (I) and Quadrature (Q) waveforms plus constellation."""
    if iq_frame.ndim != 2 or iq_frame.shape[0] != 2:
        raise ValueError(f"Expected single I/Q frame of shape (2, L), got {iq_frame.shape}.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(iq_frame[0], label="In-Phase (I)", linewidth=1.6)
    axes[0].plot(iq_frame[1], label="Quadrature (Q)", linewidth=1.6, alpha=0.85)
    axes[0].set_title(f"{modulation} Time-Domain I/Q (SNR = {snr_db} dB)")
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("Normalized Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(iq_frame[0], iq_frame[1], s=18, alpha=0.75)
    axes[1].axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].axvline(0.0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].set_title(f"{modulation} I/Q Constellation")
    axes[1].set_xlabel("In-Phase (I)")
    axes[1].set_ylabel("Quadrature (Q)")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_history(
    history: Mapping[str, Sequence[float]],
    save_path: str | Path | None = None,
) -> None:
    """Plot training/validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.get("accuracy", []), label="Train Accuracy", linewidth=1.8)
    if "val_accuracy" in history:
        axes[0].plot(history["val_accuracy"], label="Validation Accuracy", linewidth=1.8)
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.get("loss", []), label="Train Loss", linewidth=1.8)
    if "val_loss" in history:
        axes[1].plot(history["val_loss"], label="Validation Loss", linewidth=1.8)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_vs_snr(
    accuracy_by_snr: Dict[int, float],
    save_path: str | Path | None = None,
) -> None:
    """Plot held-out test classification accuracy across SNR levels."""
    snrs = sorted(accuracy_by_snr.keys())
    accs = [accuracy_by_snr[s] * 100.0 for s in snrs]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(snrs, accs, marker="o", linewidth=2.0)
    ax.set_title("Held-Out Test Classification Accuracy vs. SNR")
    ax.set_xlabel("Signal-to-Noise Ratio (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0.0, 105.0)
    ax.grid(True, alpha=0.35)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str],
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> None:
    """Plot a row-normalized confusion matrix heatmap."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Modulation")
    ax.set_ylabel("True Modulation")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
