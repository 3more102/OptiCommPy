"""The I and Q components of a complex sample use one sampling instant."""
import numpy as np
import pytest
from numba import njit

from optic.models.devices import adc, dac
from optic.utils import parameters


@njit
def set_timing_seed():
    np.random.seed(5391)


@pytest.mark.parametrize("converter, filter_flag", [(adc, "AAF"), (dac, "AIF")])
@pytest.mark.parametrize("out_rate", [64.0, 96.0])
def test_complex_conversion_shares_jitter_between_i_and_q(converter, filter_flag, out_rate):
    p = parameters()
    p.inFs = 64.0
    p.outFs = out_rate
    p.nBits = p.ENOB = 8
    setattr(p, filter_flag, False)
    ramp = np.linspace(-0.7, 0.7, 96)
    # Identical I and Q functions must remain identical at any sampling time;
    # quantizer ranges and behavior are also identical in this configuration.
    signal = ramp + 1j * ramp
    ideal = converter(signal, p)
    p.jitter = 0.6 / p.inFs
    set_timing_seed()
    sampled = converter(signal, p)
    assert sampled.shape == ideal.shape
    # Control: jitter actually altered the real samples. A no-jitter workaround
    # would preserve equality but fail this assertion.
    assert np.max(np.abs(sampled.real - ideal.real)) > 0.01
    np.testing.assert_array_equal(sampled.real, sampled.imag)
