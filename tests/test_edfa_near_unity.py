"""The modeled ASE remains finite with positive gain close to unity."""
import numpy as np
import pytest
from scipy.constants import h

from optic.models.devices import edfa
from optic.utils import parameters


@pytest.mark.parametrize("gain", [1e-20, 1e-16, 0.5, 20.0])
def test_seeded_ase_matches_canceled_formula_for_small_and_normal_gain(gain):
    params = parameters()
    params.Fs = 32e9
    params.Fc = 193.1e12
    params.G = gain
    params.NF = 4.5
    params.seed = 115
    field = np.zeros(32768, dtype=np.complex128)
    with np.errstate(divide="raise", invalid="raise"):
        noise = edfa(field, params)
    expected = h * params.Fc * params.Fs * np.expm1(
        (gain + params.NF) * np.log(10) / 10) / 2
    assert np.isfinite(noise).all()
    assert np.mean(np.abs(noise)**2) == pytest.approx(expected, rel=0.03)
    np.testing.assert_array_equal(edfa(field, params), noise)
