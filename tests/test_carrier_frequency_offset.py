"""Carrier frequency recovery for a vector and a matrix of coherent modes."""

import numpy as np
import pytest

from optic.dsp.carrierRecovery import fourthPowerFOE


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_frequency_offset_preserves_single_mode_vector(dtype):
    count, fs, order = 128, 32e9, 4
    offset = fs * 5 / (order * count)
    time = np.arange(count) / fs
    symbols = np.exp(0.25j * np.pi * (2 * (np.arange(count) % 4) + 1))
    received = (symbols * np.exp(2j * np.pi * offset * time)).astype(dtype)

    corrected, estimated = fourthPowerFOE(received, fs, order)

    assert estimated == pytest.approx(offset)
    assert corrected.shape == received.shape
    assert corrected.dtype == received.dtype
    np.testing.assert_allclose(corrected, symbols, atol=2e-7, rtol=0)


def test_frequency_offset_keeps_modes_independent():
    count, fs, order = 128, 32e9, 4
    offsets = fs * np.array([3, -6]) / (order * count)
    time = np.arange(count) / fs
    symbols = np.exp(0.25j * np.pi * (2 * (np.arange(count) % 4) + 1))
    symbols = np.column_stack((symbols, symbols[::-1]))
    received = symbols * np.exp(2j * np.pi * time[:, None] * offsets)

    corrected, estimated = fourthPowerFOE(received, fs, order)

    assert corrected.shape == received.shape
    np.testing.assert_allclose(estimated, offsets, atol=1e-7, rtol=0)
    np.testing.assert_allclose(corrected, symbols, atol=2e-12, rtol=0)
