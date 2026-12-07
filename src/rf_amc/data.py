"""Dataset loading, I/Q preprocessing, and leak-free stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplits:
    """Container for strictly disjoint train, validation, and test splits."""

    X_train: np.ndarray
    y_train: np.ndarray
    snr_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    snr_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    snr_test: np.ndarray
    classes: List[str]
    snrs_unique: List[int]
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def load_radioml2016(path: str | Path) -> Dict[Tuple[str, int], np.ndarray]:
    """Load the RadioML 2016.10a pickle dictionary safely.

    Expected structure: {(modulation: str, snr_db: int): np.ndarray of shape (N, 2, 128)}.
    """
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"RadioML dataset not found at '{dataset_path}'. "
            "Download RML2016.10a_dict.pkl from DeepSig (see README.md) or run with --synthetic."
        )

    with dataset_path.open("rb") as handle:
        raw_dict = pickle.load(handle, encoding="latin1")

    if not isinstance(raw_dict, dict) or not raw_dict:
        raise ValueError(f"Expected non-empty dict in {dataset_path}, got {type(raw_dict).__name__}.")

    return raw_dict


def normalize_iq_frames(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize each I/Q frame to unit average complex power.

    For frame shape (2, L) where row 0 is I and row 1 is Q, computes:
        rms = sqrt(mean(I^2 + Q^2) + eps)
    Dividing both I and Q by the same scalar rms preserves relative I/Q amplitude
    and instantaneous phase atan2(Q, I), preventing constellation distortion.
    """
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"Expected I/Q tensor of shape (N, 2, L), got {X.shape}.")

    X_float = np.asarray(X, dtype=np.float32)
    complex_power = np.mean(X_float[:, 0, :] ** 2 + X_float[:, 1, :] ** 2, axis=1, keepdims=True)
    rms = np.sqrt(complex_power + eps)[:, :, np.newaxis]
    return (X_float / rms).astype(np.float32)


def iq_to_channels_last(X: np.ndarray) -> np.ndarray:
    """Transpose I/Q frames from (N, 2, L) to channels-last (N, L, 2).

    IMPORTANT: Uses explicit axis transposition rather than reshape so that
    output[n, t, 0] == I[n, t] and output[n, t, 1] == Q[n, t] for all timesteps t.
    """
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"Expected I/Q tensor of shape (N, 2, L), got {X.shape}.")
    return np.transpose(X, (0, 2, 1)).copy()


def flatten_iq_dict(
    raw_dict: Dict[Tuple[str, int], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[int]]:
    """Convert {(mod, snr): (N, 2, L)} dict into aligned arrays (X, y_int, snr_int)."""
    classes = sorted({key[0] for key in raw_dict.keys()})
    snrs_unique = sorted({int(key[1]) for key in raw_dict.keys()})
    class_to_idx = {mod: idx for idx, mod in enumerate(classes)}

    frames: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    snrs: List[np.ndarray] = []

    for mod in classes:
        for snr in snrs_unique:
            if (mod, snr) not in raw_dict:
                continue
            batch = np.asarray(raw_dict[(mod, snr)], dtype=np.float32)
            if batch.ndim != 3 or batch.shape[1] != 2:
                raise ValueError(
                    f"Invalid frame shape for ({mod}, {snr}): expected (N, 2, L), got {batch.shape}."
                )
            n_samples = batch.shape[0]
            frames.append(batch)
            labels.append(np.full(n_samples, class_to_idx[mod], dtype=np.int32))
            snrs.append(np.full(n_samples, snr, dtype=np.int32))

    X = np.concatenate(frames, axis=0)
    y = np.concatenate(labels, axis=0)
    snr_arr = np.concatenate(snrs, axis=0)
    return X, y, snr_arr, classes, snrs_unique


def prepare_dataset_splits(
    raw_dict: Dict[Tuple[str, int], np.ndarray],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    normalize: bool = True,
    random_seed: int = 42,
) -> DatasetSplits:
    """Build strictly disjoint, (modulation, SNR)-stratified train/val/test splits."""
    total = train_ratio + val_ratio + test_ratio
    if not (0.999 <= total <= 1.001):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")

    X, y, snr_arr, classes, snrs_unique = flatten_iq_dict(raw_dict)
    if normalize:
        X = normalize_iq_frames(X)

    # Composite stratification key ensures every (modulation, SNR) cell is balanced across splits.
    snr_to_idx = {s: idx for idx, s in enumerate(snrs_unique)}
    strat_keys = np.array(
        [int(cls_i) * len(snrs_unique) + snr_to_idx[int(s)] for cls_i, s in zip(y, snr_arr)],
        dtype=np.int32,
    )

    indices = np.arange(len(y))
    holdout_ratio = val_ratio + test_ratio
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        random_state=random_seed,
        stratify=strat_keys,
    )

    test_share_of_holdout = test_ratio / holdout_ratio
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=test_share_of_holdout,
        random_state=random_seed,
        stratify=strat_keys[holdout_idx],
    )

    return DatasetSplits(
        X_train=X[train_idx],
        y_train=y[train_idx],
        snr_train=snr_arr[train_idx],
        X_val=X[val_idx],
        y_val=y[val_idx],
        snr_val=snr_arr[val_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
        snr_test=snr_arr[test_idx],
        classes=classes,
        snrs_unique=snrs_unique,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
    )
