"""Check the linear OSNR model against its closed-form ASE recurrence."""
import numpy as np
import pytest
from scipy.constants import h

from optic.comm.metrics import calcLinOSNR


@pytest.mark.parametrize("attenuation, noise_figure", [(0.0, 0.0), (0.0, 4.5), (0.2, 4.5)])
def test_span_osnr_matches_closed_form(attenuation, noise_figure):
    spans, pin, length, input_osnr = 4, -3.0, 80.0, 31.0
    frequency, bandwidth = 193.1e12, 12.5e9
    signal_w = 1e-3 * 10 ** (pin / 10)
    initial_noise = signal_w / 10 ** (input_osnr / 10)
    ase = (10 ** ((attenuation * length + noise_figure) / 10) - 1) * h * frequency * bandwidth
    expected = 10 * np.log10(signal_w / (initial_noise + np.arange(spans + 1) * ase))
    with np.errstate(divide="raise", invalid="raise"):
        observed = calcLinOSNR(spans, pin, attenuation, length, input_osnr, noise_figure)
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
