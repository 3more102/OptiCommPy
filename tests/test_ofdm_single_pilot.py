"""Single-pilot flat-channel estimation with an analytic reference."""

from types import SimpleNamespace

import numpy as np
import pytest

from optic.comm.ofdm import demodulateOFDM, modulateOFDM


@pytest.mark.parametrize("nfft", [4, 8, 16])
@pytest.mark.parametrize("prefix", [0, 2])
@pytest.mark.parametrize("gain", [0.25, 1.25 + 0.75j, -0.25 + 0.5j, -1.0j])
@pytest.mark.parametrize("pilot_index", [0, -1])
def test_one_pilot_flat_channel(nfft, prefix, gain, pilot_index):
    pilot_index %= nfft
    param = SimpleNamespace(
        Nfft=nfft,
        G=prefix,
        SpS=1,
        pilot=0.5 - 0.25j,
        pilotCarriers=np.array([pilot_index], dtype=int),
        returnChannel=True,
    )
    rng = np.random.default_rng(183)
    symbols = (rng.normal(size=3 * (nfft - 1)) +
               1j * rng.normal(size=3 * (nfft - 1))).astype(np.complex64)
    received = modulateOFDM(symbols, param) * gain
    decoded, estimated = demodulateOFDM(received, param)

    # Every bin of a frequency-flat channel has the same known complex gain.
    np.testing.assert_allclose(estimated, np.full(nfft, gain), atol=1e-6)
    np.testing.assert_allclose(decoded, symbols, atol=2e-6)


@pytest.mark.parametrize("pilot_count", [2, 3, 4])
@pytest.mark.parametrize("prefix", [0, 2])
def test_multiple_pilot_flat_channel_unchanged(pilot_count, prefix):
    nfft = 8
    gain = 0.75 + 0.125j
    param = SimpleNamespace(
        Nfft=nfft,
        G=prefix,
        SpS=1,
        pilot=0.5 - 0.25j,
        pilotCarriers=np.arange(pilot_count, dtype=int) * 2,
        returnChannel=True,
    )
    rng = np.random.default_rng(251)
    symbols = (rng.normal(size=2 * (nfft - pilot_count)) +
               1j * rng.normal(size=2 * (nfft - pilot_count))).astype(np.complex64)
    received = modulateOFDM(symbols, param) * gain
    decoded, estimated = demodulateOFDM(received, param)

    np.testing.assert_allclose(estimated, np.full(nfft, gain), atol=1e-6)
    np.testing.assert_allclose(decoded, symbols, atol=2e-6)
