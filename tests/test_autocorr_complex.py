"""Complex optical autocorrelation must retain phase in nonzero lags."""
import numpy as np
import pytest

from optic.dsp.core import autocorr, estimateWhiteningFilter


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_lags_match_direct_hermitian_reference(dtype):
    x = np.array([1 + 2j, 2 - 4j, 3 + 1j, 4j, -2 + 1j], dtype=dtype)
    expected = [np.vdot(x[:len(x) - k], x[k:]) / (len(x) - k)
                for k in range(len(x))]
    assert np.imag(expected[1]) != 0
    np.testing.assert_allclose(autocorr(x, len(x)), expected, atol=1e-6)
    np.testing.assert_allclose(estimateWhiteningFilter(x, 2),
                               [1, -expected[1] / expected[0]], atol=1e-7)


def test_integer_samples_do_not_wrap_before_accumulation():
    x = np.array([20000, -30000, 10000], dtype=np.int16)
    np.testing.assert_allclose(autocorr(x, 2), [1.4e9 / 3, -4.5e8])


@pytest.mark.parametrize("n_taps", [0, 4])
def test_empty_or_unsupported_lags_have_clear_error(n_taps):
    with pytest.raises(ValueError, match="between 1 and"):
        autocorr(np.arange(3.0), n_taps)


def test_real_input_returns_real_unbiased_lags():
    np.testing.assert_allclose(autocorr(np.array([1.0, 2.0, 3.0]), 3),
                               [14/3, 4.0, 3.0])
