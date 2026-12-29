"""Centered-bin OFDM modulation for even and odd complex FFT sizes."""

from types import SimpleNamespace

import numpy as np
import pytest

from optic.comm.ofdm import demodulateOFDM, modulateOFDM


@pytest.mark.parametrize("nfft", [3, 5, 7, 8, 10])
@pytest.mark.parametrize("sps", [1, 2, 3, 4])
@pytest.mark.parametrize("prefix", [0, 2])
def test_modulate_ofdm_centered_bins_and_prefix(nfft, sps, prefix):
    pilot = 0.5 - 0.25j
    pilot_carriers = np.array([0], dtype=int)
    null_carriers = np.array([nfft - 1], dtype=int)
    param = SimpleNamespace(
        Nfft=nfft, G=prefix, SpS=sps, pilot=pilot,
        pilotCarriers=pilot_carriers, nullCarriers=null_carriers,
    )
    rng = np.random.default_rng(98)
    symbols = (rng.normal(size=(2, nfft - 2)) +
               1j * rng.normal(size=(2, nfft - 2))).astype(np.complex64)
    outputs = modulateOFDM(symbols.ravel(), param).reshape(2, -1)

    # Direct inverse DFT, independent of NumPy's FFT shift/padding functions.
    length = nfft * sps
    k = np.arange(nfft) - nfft // 2
    w = np.exp(2j * np.pi * np.outer(k, np.arange(length)) / length)
    spectrum = np.column_stack((
        np.full(2, pilot), symbols, np.zeros(2)
    ))
    body = spectrum @ w / np.sqrt(length)
    prefix_samples = body[:, length - sps * prefix:]
    expected = np.concatenate((prefix_samples, body), axis=1)
    np.testing.assert_allclose(outputs, expected, atol=5e-7, rtol=5e-7)


@pytest.mark.parametrize("nfft", [3, 5, 7, 8, 10])
@pytest.mark.parametrize("prefix", [0, 2])
def test_complex_ofdm_round_trip_at_one_sample_per_symbol(nfft, prefix):
    param = SimpleNamespace(Nfft=nfft, G=prefix, SpS=1)
    symbols = (np.arange(3 * nfft) - 4 +
               1j * np.arange(3 * nfft)[::-1]).astype(np.complex64)
    transmitted = modulateOFDM(symbols, param)
    recovered = demodulateOFDM(transmitted.copy(), param)

    np.testing.assert_allclose(recovered, symbols, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("nfft", [4, 8, 10])
@pytest.mark.parametrize("sps", [1, 2, 3])
def test_even_hermitian_modulation_remains_real(nfft, sps):
    param = SimpleNamespace(Nfft=nfft, G=2, SpS=sps, hermitSymmetry=True)
    size = nfft // 2 - 1
    symbols = (np.arange(2 * size) - 4 +
               1j * np.arange(2 * size)[::-1]).astype(np.complex64)
    transmitted = modulateOFDM(symbols, param)
    np.testing.assert_allclose(transmitted.imag, 0, atol=1e-6)
    if sps == 1:
        np.testing.assert_allclose(
            demodulateOFDM(transmitted.copy(), param), symbols, atol=2e-6
        )
