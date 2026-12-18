"""Check that TX carrier-grid metadata describes the waveform actually emitted."""

import numpy as np
import pytest

from optic.models.tx import simpleWDMTx
from optic.utils import parameters


def transmitter_settings(channels, seed, power):
    setting = parameters()
    setting.M = 4
    setting.Rs = 16e9
    setting.SpS = 4
    setting.pulseType = "nrz"
    setting.nBits = 64
    setting.seed = seed
    setting.nChannels = channels
    setting.wdmGridSpacing = 8e9
    setting.powerPerChannel = power
    setting.prgsBar = False
    return setting


@pytest.mark.parametrize("channels", [1, 2, 4, 5])
def test_grid_matches_each_transmitted_channel(channels):
    seed = 21
    powers = [-3 - k for k in range(channels)]
    options = transmitter_settings(channels, seed, powers)
    optical, symbols, returned = simpleWDMTx(options)

    grid = returned.wdmFreqGrid
    assert grid.shape == (symbols.shape[-1],) == (channels,)
    assert np.mean(grid) == 0
    np.testing.assert_array_equal(np.diff(grid), np.full(channels - 1, 8e9))

    # Compare the transmitted waveform to isolated, seeded carrier references
    # shifted using the returned grid. Distinct powers expose any index shift.
    t = np.arange(len(optical)) / (options.Rs * options.SpS)
    reconstructed = np.zeros_like(optical)
    for channel, center in enumerate(grid):
        single, single_symbols, _ = simpleWDMTx(
            transmitter_settings(1, seed + channel, powers[channel])
        )
        np.testing.assert_array_equal(single_symbols[:, :, 0], symbols[:, :, channel])
        reconstructed += single * np.exp(2j * np.pi * center * t)[:, None]
    np.testing.assert_allclose(optical, reconstructed, rtol=1e-10, atol=1e-13)
