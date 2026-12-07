"""Unit tests for I/Q preprocessing, phase preservation, and leak-free splitting."""

from __future__ import annotations

import numpy as np
import pytest

from rf_amc.config import load_config
from rf_amc.data import (
    iq_to_channels_last,
    normalize_iq_frames,
    prepare_dataset_splits,
)
from rf_amc.synthetic import generate_synthetic_iq_dataset


def test_iq_to_channels_last_preserves_phase_pairing():
    """Verify (2, L) -> (L, 2) transposition keeps I[t] and Q[t] paired at every timestep t.

    A naive reshape((1, L, 2)) interleaves adjacent I samples with I samples and
    Q samples with Q samples; explicit axis permutation must preserve exact pairing.
    """
    L = 128
    i_wave = np.arange(L, dtype=np.float32)
    q_wave = 1000.0 + np.arange(L, dtype=np.float32)
    frame = np.stack([i_wave, q_wave], axis=0)[np.newaxis, :, :]  # (1, 2, 128)

    transposed = iq_to_channels_last(frame)
    assert transposed.shape == (1, L, 2)
    np.testing.assert_array_equal(transposed[0, :, 0], i_wave)
    np.testing.assert_array_equal(transposed[0, :, 1], q_wave)


def test_normalize_iq_frames_unit_power_and_phase_invariance():
    """Per-frame complex power normalization must yield unit RMS and preserve atan2(Q, I)."""
    raw = generate_synthetic_iq_dataset(mods=("QPSK",), snrs=(12,), samples_per_cell=10, random_seed=7)
    X = raw[("QPSK", 12)] * 7.5  # Arbitrary gain scaling

    X_norm = normalize_iq_frames(X)
    rms_power = np.mean(X_norm[:, 0, :] ** 2 + X_norm[:, 1, :] ** 2, axis=1)
    np.testing.assert_allclose(rms_power, np.ones_like(rms_power), atol=1e-5)

    orig_phase = np.arctan2(X[:, 1, :], X[:, 0, :])
    norm_phase = np.arctan2(X_norm[:, 1, :], X_norm[:, 0, :])
    np.testing.assert_allclose(norm_phase, orig_phase, atol=1e-5)


def test_stratified_split_zero_leakage_and_cell_balance():
    """Train, validation, and test splits must be strictly disjoint and balanced per (mod, snr)."""
    raw = generate_synthetic_iq_dataset(
        mods=("BPSK", "QPSK", "QAM16"),
        snrs=(-6, 0, 12),
        samples_per_cell=40,
        random_seed=42,
    )
    splits = prepare_dataset_splits(
        raw,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        normalize=True,
        random_seed=42,
    )

    train_set = set(splits.train_indices.tolist())
    val_set = set(splits.val_indices.tolist())
    test_set = set(splits.test_indices.tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set) + len(val_set) + len(test_set) == 3 * 3 * 40

    # Every (mod, snr) cell of 40 samples -> 28 train, 6 val, 6 test
    for cls_idx in range(len(splits.classes)):
        for snr in splits.snrs_unique:
            assert int(np.sum((splits.y_train == cls_idx) & (splits.snr_train == snr))) == 28
            assert int(np.sum((splits.y_val == cls_idx) & (splits.snr_val == snr))) == 6
            assert int(np.sum((splits.y_test == cls_idx) & (splits.snr_test == snr))) == 6


def test_default_config_loads_and_validates():
    cfg = load_config("configs/default.yaml")
    assert cfg.model.architecture in {"iq_conv1d", "iq_conv2d"}
    assert pytest.approx(cfg.dataset.train_ratio + cfg.dataset.val_ratio + cfg.dataset.test_ratio) == 1.0
