"""Unit tests for AMC model architectures and I/Q Permute layer integrity."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from rf_amc.models import build_iq_conv1d, build_model


def test_conv1d_permute_layer_preserves_iq_alignment():
    """Directly inspect the first Permute layer inside iq_conv1d to prove I/Q alignment."""
    model = build_iq_conv1d(num_classes=6, frame_length=128)
    permute_layer = model.get_layer("iq_transpose_to_channels_last")

    i_vals = np.linspace(1.0, 128.0, 128, dtype=np.float32)
    q_vals = np.linspace(-1.0, -128.0, 128, dtype=np.float32)
    sample = np.stack([i_vals, q_vals], axis=0)[np.newaxis, :, :]  # (1, 2, 128)

    out = permute_layer(tf.constant(sample)).numpy()
    assert out.shape == (1, 128, 2)
    np.testing.assert_allclose(out[0, :, 0], i_vals)
    np.testing.assert_allclose(out[0, :, 1], q_vals)


@pytest.mark.parametrize("arch", ["iq_conv1d", "iq_conv2d"])
def test_model_forward_pass_and_probability_simplex(arch: str):
    """Both architectures must map (batch, 2, 128) to valid class probability distributions."""
    num_classes = 11
    model = build_model(architecture=arch, num_classes=num_classes, frame_length=128)
    x = np.random.default_rng(0).normal(size=(8, 2, 128)).astype(np.float32)

    probs = model.predict(x, verbose=0)
    assert probs.shape == (8, num_classes)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(8), atol=1e-5)


def test_unknown_architecture_raises():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model(architecture="invalid_arch", num_classes=6)
