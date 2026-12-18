"""Peak-field normalization must not overflow just to form the amplitude."""
import numpy as np
import pytest

from optic.dsp.core import anorm


@pytest.mark.parametrize("dtype,scale", [(np.complex64, 3e38), (np.complex128, 1.5e308),
                                       (np.complex128, 1e-310), (np.complex128, 1.0)])
def test_complex_scale_preserves_iq_ratio_and_unit_peak(dtype, scale):
    x = np.array([complex(scale, -scale), complex(scale / 2, 0)], dtype=dtype)
    expected = np.array([1 - 1j, 0.5]) / np.sqrt(2)
    actual = anorm(x)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0)
    assert actual.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_dark_field_stays_dark_with_original_precision(dtype):
    x = np.zeros((4, 2), dtype=dtype)
    result = anorm(x)
    np.testing.assert_array_equal(result, x)
    assert result.dtype == dtype
