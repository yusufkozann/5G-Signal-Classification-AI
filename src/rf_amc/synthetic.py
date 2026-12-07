"""Deterministic synthetic RF I/Q baseband generator for testing and smoke-test demos.

NOTE: Synthetic AWGN baseband signals are provided strictly for reproducible unit tests
and offline pipeline verification without the external RadioML 2016.10a file. They are
not a substitute for real RadioML 2016.10a benchmarks.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple
import numpy as np


DEFAULT_SYNTHETIC_MODS: Tuple[str, ...] = ("BPSK", "QPSK", "8PSK", "PAM4", "QAM16", "QAM64")
DEFAULT_SYNTHETIC_SNRS: Tuple[int, ...] = (-10, -4, 0, 6, 12, 18)


def _constellation(mod: str) -> np.ndarray:
    """Return unit-average-energy complex constellation points for a digital scheme."""
    if mod == "BPSK":
        pts = np.array([-1.0 + 0j, 1.0 + 0j], dtype=np.complex64)
    elif mod == "QPSK":
        angles = np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)
        pts = np.exp(1j * angles).astype(np.complex64)
    elif mod == "8PSK":
        angles = np.arange(8) * (2.0 * np.pi / 8.0)
        pts = np.exp(1j * angles).astype(np.complex64)
    elif mod == "PAM4":
        pts = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex64)
    elif mod == "QAM16":
        levels = np.array([-3.0, -1.0, 1.0, 3.0])
        xv, yv = np.meshgrid(levels, levels)
        pts = (xv.ravel() + 1j * yv.ravel()).astype(np.complex64)
    elif mod == "QAM64":
        levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0])
        xv, yv = np.meshgrid(levels, levels)
        pts = (xv.ravel() + 1j * yv.ravel()).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported synthetic modulation: '{mod}'")

    avg_power = np.mean(np.abs(pts) ** 2)
    return (pts / np.sqrt(avg_power)).astype(np.complex64)


def generate_synthetic_iq_dataset(
    mods: Sequence[str] = DEFAULT_SYNTHETIC_MODS,
    snrs: Iterable[int] = DEFAULT_SYNTHETIC_SNRS,
    samples_per_cell: int = 60,
    frame_length: int = 128,
    samples_per_symbol: int = 4,
    random_seed: int = 42,
) -> Dict[Tuple[str, int], np.ndarray]:
    """Generate a RadioML-compatible dict {(mod, snr): np.ndarray(N, 2, frame_length)}."""
    if frame_length % samples_per_symbol != 0:
        raise ValueError("frame_length must be divisible by samples_per_symbol.")

    rng = np.random.default_rng(random_seed)
    n_symbols = frame_length // samples_per_symbol
    dataset: Dict[Tuple[str, int], np.ndarray] = {}

    for mod in mods:
        alphabet = _constellation(mod)
        for snr_db in snrs:
            snr_linear = 10.0 ** (snr_db / 10.0)
            noise_std = np.sqrt(1.0 / (2.0 * snr_linear))

            sym_indices = rng.integers(0, len(alphabet), size=(samples_per_cell, n_symbols))
            symbols = alphabet[sym_indices]
            clean_signal = np.repeat(symbols, samples_per_symbol, axis=1)

            # Apply mild random phase offset per frame to simulate imperfect carrier sync.
            phase_offsets = rng.uniform(-np.pi / 12.0, np.pi / 12.0, size=(samples_per_cell, 1))
            clean_signal = clean_signal * np.exp(1j * phase_offsets)

            noise = (
                rng.normal(0.0, noise_std, size=clean_signal.shape)
                + 1j * rng.normal(0.0, noise_std, size=clean_signal.shape)
            )
            rx = clean_signal + noise

            iq = np.stack([rx.real, rx.imag], axis=1).astype(np.float32)
            dataset[(mod, int(snr_db))] = iq

    return dataset
