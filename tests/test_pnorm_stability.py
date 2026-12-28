"""Regression checks for scale-stable average power normalization."""

import numpy as np
import pytest

from optic.dsp.core import pnorm


@pytest.mark.parametrize(
    "dtype, scale",
    [
        (np.float32, 1e30),
        (np.float32, 1e-30),
        (np.float64, 1e200),
        (np.float64, 1e-200),
    ],
)
def test_pnorm_preserves_finite_real_signal_at_extreme_scale(dtype, scale):
    signal = np.asarray([scale, -2 * scale], dtype=dtype)
    before = signal.copy()
    expected = np.array([1.0, -2.0]) / np.sqrt(2.5)

    result = pnorm(signal)

    assert result.dtype == dtype
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(signal, before)


@pytest.mark.parametrize(
    "dtype, scale",
    [
        (np.complex64, 1e30),
        (np.complex64, 1e-30),
        (np.complex128, 1e200),
        (np.complex128, 1e-200),
        (np.complex128, 1.7e308),
        (np.complex128, np.nextafter(0.0, 1.0)),
    ],
)
def test_pnorm_preserves_finite_complex_signal_at_extreme_scale(dtype, scale):
    signal = np.asarray([complex(0.0, scale), complex(scale, scale)], dtype=dtype)
    expected = np.array([1j, 1 + 1j]) / np.sqrt(1.5)

    result = pnorm(signal)

    assert result.dtype == dtype
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "signal",
    [
        np.asarray([30000, -30000], dtype=np.int16),
        np.asarray([-(2**63), 2**63 - 1], dtype=np.int64),
        np.asarray([2**64 - 1, 2**64 - 1], dtype=np.uint64),
    ],
)
def test_pnorm_does_not_square_integer_adc_samples_in_integer_dtype(signal):
    expected = np.sign(signal.astype(np.float64))

    result = pnorm(signal)

    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0)
    assert result.dtype == np.float64


def test_pnorm_preserves_global_mode_power_ratio_with_noncontiguous_arrays():
    data = np.array([[1e200, 2e200, 0.0], [-1e200, -2e200, 0.0]])
    signal = data[:, :2]
    expected = np.array([[1.0, 2.0], [-1.0, -2.0]]) / np.sqrt(2.5)

    result = pnorm(signal)

    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0)


def test_pnorm_preserves_empty_and_nonfinite_behavior():
    assert pnorm(np.array([], dtype=np.float64)).size == 0
    np.testing.assert_array_equal(pnorm(np.array([1.0, np.inf])), [0.0, np.nan])
    assert np.isnan(pnorm(np.array([0.0, 0.0]))).all()
