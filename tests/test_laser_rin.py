"""Intensity fluctuations alone must not generate optical phase noise."""

from types import SimpleNamespace

import numpy as np
import pytest

from optic.models.devices import basicLaserModel


@pytest.mark.parametrize("frequency", [0, 7e6])
def test_laser_rin_preserves_phase_and_real_power_variance(frequency):
    variance = 1e-8
    config = SimpleNamespace(
        P=0, lw=0, RIN_var=variance, Ns=32768, Fs=1e9, freqShift=frequency, seed=475
    )
    field = basicLaserModel(config)
    carrier = np.exp(2j * np.pi * frequency * np.arange(config.Ns) / config.Fs)
    baseband = field / carrier

    np.testing.assert_allclose(baseband.imag, 0, rtol=0, atol=1e-12)
    assert np.min(baseband.real) > 0
    power = np.abs(field) ** 2
    assert np.mean(power) == pytest.approx(1e-3, rel=0.01)
    assert np.var(power) == pytest.approx(variance, rel=0.05)
    np.testing.assert_array_equal(field, basicLaserModel(config))


def test_laser_clips_negative_gaussian_power_without_phase_flips():
    config = SimpleNamespace(P=0, lw=0, RIN_var=1e-6, Ns=32768, Fs=1e9, seed=625)
    field = basicLaserModel(config)

    np.testing.assert_array_equal(field.imag, np.zeros(config.Ns))
    assert np.all(field.real >= 0)
    # For nominal power 1 mW and standard deviation 1 mW, Gaussian power
    # samples fall below zero with probability Phi(-1), about 15.9%.
    assert np.mean(field == 0) == pytest.approx(0.1587, abs=0.012)


def test_laser_without_rin_retains_nominal_field():
    config = SimpleNamespace(P=0, lw=0, RIN_var=0, Ns=16, Fs=1e9, seed=325)

    np.testing.assert_allclose(basicLaserModel(config), np.sqrt(1e-3))
