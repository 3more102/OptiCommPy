import numpy as np
import pytest
from optic.dsp.core import blockwiseFFTConv

@pytest.mark.parametrize("nfft", [4, 8, 32, None])
@pytest.mark.parametrize("x,h", [
    (np.arange(14.), np.array([1+2j, -2j, 3, 2-1j])),
    (np.arange(14.), np.array([1., -2., 3., 2.])),
    (np.arange(14.) + 2j, np.array([1., -2., 3., 2.])),
    (np.arange(14.) + 2j, np.array([1+2j, -2j, 3, 2-1j])),
])
def test_time_domain_complex_overlap_save(nfft, x, h):
    full = np.convolve(x, h)
    d = (len(h)-1)//2
    expected = full[d:d+len(x)]
    got = blockwiseFFTConv(x, h, NFFT=nfft)
    np.testing.assert_allclose(got, expected, atol=1e-10)
    assert np.iscomplexobj(got) == (np.any(np.imag(x)) or np.any(np.imag(h)))

def test_invalid_fft_size_raises_documented_value_error():
    with pytest.raises(ValueError, match="FFT size"):
        blockwiseFFTConv(np.arange(5.), np.ones(4), 3)
