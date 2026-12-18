"""Build the phase increment standard deviation without squaring it."""
import numpy as np
import pytest

from optic.dsp.core import phaseNoise


@pytest.mark.parametrize("linewidth, period", [
    (1e308, 1e-308), (1e-200, 1e-200), (1e200, 1e200), (1e5, 1e-12),
])
def test_seeded_random_walk_rescales_without_variance_overflow(linewidth, period):
    reference = phaseNoise(1.0, 32, 1.0, 19)
    scale = np.sqrt(linewidth) * np.sqrt(period)
    path = phaseNoise(linewidth, 32, period, 19)
    assert np.isfinite(path).all()
    np.testing.assert_allclose(path / scale, reference, rtol=1e-12, atol=0)


@pytest.mark.parametrize("linewidth, period", [(0.0, 1.0), (1.0, 0.0)])
def test_zero_linewidth_or_sampling_interval_produces_no_phase_noise(linewidth, period):
    np.testing.assert_array_equal(phaseNoise(linewidth, 16, period, 19), np.zeros(16))
