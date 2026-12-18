"""The inverse of zero accumulated chromatic dispersion is identity."""

import numpy as np
import pytest

from optic.dsp.equalization import edc
from optic.utils import parameters


@pytest.mark.parametrize("length,dispersion", [(0, 16), (50, 0)])
@pytest.mark.parametrize("shape", [(17,), (17, 1), (17, 2)])
def test_edc_is_an_exact_identity_for_zero_accumulated_dispersion(length, dispersion, shape):
    rng = np.random.default_rng(33)
    samples = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    param = parameters()
    param.Fs = 64e9
    param.L = length
    param.D = dispersion

    with np.errstate(divide="raise", invalid="raise"):
        restored = edc(samples, param)

    assert restored.shape == samples.shape
    assert restored.dtype == samples.dtype
    assert not np.shares_memory(restored, samples)
    np.testing.assert_array_equal(restored, samples)
