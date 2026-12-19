"""Exact finite-record integer delays cannot wrap through an FFT kernel."""
import numpy as np
import pytest

from optic.dsp.core import delaySignal


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("samples", [16, -16, 32, -32, 65, -65, 95, -95, 192, -192])
def test_whole_sample_delay_zero_fills_without_fft_wrap(dtype, samples):
    rng = np.random.default_rng(484)
    x = rng.standard_normal(95)
    if dtype == np.complex64:
        x = x + 1j * rng.standard_normal(95)
    x = x.astype(dtype)
    original = x.copy()
    y = delaySignal(x, samples / 8, Fs=8, NFFT=64)
    expected = np.array(
        [x[k - samples] if 0 <= k - samples < x.size else 0 for k in range(x.size)],
        dtype=np.result_type(dtype, np.float64),
    )
    np.testing.assert_allclose(y, expected, rtol=0, atol=5e-7)
    np.testing.assert_array_equal(x, original)
    assert y.dtype == expected.dtype
    assert not np.shares_memory(x, y)
