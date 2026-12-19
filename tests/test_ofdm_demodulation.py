"""OFDM demodulation must keep the complex spectrum and the time-domain input."""

from types import SimpleNamespace

import numpy as np
import pytest

from optic.comm.ofdm import demodulateOFDM


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("prefix", [0, 3])
def test_ofdm_demodulation_keeps_quadrature_and_capture(hermitian, read_only, prefix):
    nfft = 16
    count = nfft // 2 - 1 if hermitian else nfft
    rng = np.random.default_rng(475)
    wanted = rng.normal(size=(3, count)) + 1j * rng.normal(size=(3, count))
    if hermitian:
        zeros = np.zeros((len(wanted), 1))
        bins = np.concatenate([zeros, wanted, zeros, wanted[:, ::-1].conj()], axis=1)
    else:
        bins = wanted
    samples = np.fft.ifft(np.fft.ifftshift(bins, axes=-1), axis=-1) * np.sqrt(nfft)
    if hermitian:
        assert np.max(np.abs(samples.imag)) < 1e-12
        samples = samples.real
    if prefix:
        samples = np.concatenate([samples[:, -prefix:], samples], axis=1)
    capture = samples.ravel()
    original = capture.copy()
    if read_only:
        capture.flags.writeable = False
    config = SimpleNamespace(Nfft=nfft, G=prefix, hermitSymmetry=hermitian)

    recovered = demodulateOFDM(capture, config)

    np.testing.assert_allclose(recovered, wanted.ravel(), atol=1e-12)
    np.testing.assert_array_equal(capture, original)
    assert not np.shares_memory(capture, recovered)
