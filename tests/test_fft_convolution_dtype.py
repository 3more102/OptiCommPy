"""Check overlap-save convolution against direct linear convolution."""

import numpy as np
import pytest

from optic.dsp.core import blockwiseFFTConv


@pytest.mark.parametrize(
    ("complex_input", "complex_taps"),
    [(False, True), (True, False), (True, True), (False, False)],
)
def test_time_domain_taps_preserve_complex_convolution(complex_input, complex_taps):
    rng = np.random.default_rng(91)
    x = rng.normal(size=101)
    h = np.array([0.25, -0.5, 1.0, 0.5, -0.125])
    if complex_input:
        # A purely in-phase optical field can still be represented as complex I/Q.
        x = x.astype(complex)
    if complex_taps:
        h = h + 1j * np.array([0.5, 0.0, -1.0, 0.125, 0.25])

    actual = blockwiseFFTConv(x, h, NFFT=16)
    start = (len(h) - 1) // 2
    expected = np.convolve(x, h)[start : start + len(x)]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert np.iscomplexobj(actual) == (complex_input or complex_taps)
