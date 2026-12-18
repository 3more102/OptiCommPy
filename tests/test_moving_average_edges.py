"""Centered optical-DSP smoothing must support identity and zero-padded edges."""
import numpy as np
import pytest

from optic.dsp.core import movingAverage


def test_one_sample_window_is_an_exact_identity():
    x = np.array([1+2j, -1j, 0, 2], dtype=np.complex64)
    result = movingAverage(x, 1)
    np.testing.assert_array_equal(result, x)
    assert result.dtype == x.dtype


@pytest.mark.parametrize("window", [2, 3, 7])
def test_integer_samples_keep_fractions_and_zero_padded_centering(window):
    x = np.array([[1, -1], [2, 4], [5, 2]], dtype=np.int16)
    wanted = np.zeros(x.shape, dtype=float)
    for row in range(len(x)):
        for index in range(row - window // 2, row - window // 2 + window):
            if 0 <= index < len(x):
                wanted[row] += x[index]
    np.testing.assert_allclose(movingAverage(x, window), wanted / window, atol=1e-12)


@pytest.mark.parametrize("window", [0, -1, 1.5])
def test_window_must_be_a_positive_integer(window):
    with pytest.raises(ValueError, match="positive integer"):
        movingAverage(np.ones(3), window)


def test_empty_capture_keeps_shape():
    x = np.empty((0, 2), dtype=np.float32)
    assert movingAverage(x, 3).shape == (0, 2)
