"""Check receiver noise seeds through both coherent detector entry points."""

import numpy as np
import pytest

from optic.models.devices import coherentReceiver, pdmCoherentReceiver
from optic.utils import parameters


def make_parameters(**values):
    param = parameters()
    vars(param).update(values)
    return param


@pytest.mark.parametrize("dual", [False, True], ids=["single", "dual"])
def test_none_seed_matches_omission(dual):
    n = 32
    sig = (np.arange(n) - n / 2 + 1j * np.arange(n)[::-1]) / n
    lo = np.full(n, 1 + 0.2j)
    if dual:
        receiver = pdmCoherentReceiver
        sig = np.column_stack((sig, 1j * sig[::-1]))
        expected = sig * np.conj(lo[:, None]) * np.array([1, -1]) / np.sqrt(2)
    else:
        receiver = coherentReceiver
        expected = sig * np.conj(lo)

    front_end = make_parameters(Fs=64e9)
    omitted = make_parameters(ideal=True)
    unset = make_parameters(ideal=True, seed=None)
    np.testing.assert_allclose(receiver(sig, lo, front_end, omitted), expected, atol=1e-15)
    np.testing.assert_allclose(receiver(sig, lo, front_end, unset), expected, atol=1e-15)
    assert unset.seed is None


@pytest.mark.parametrize("dual", [False, True], ids=["single", "dual"])
def test_integer_seed_remains_reproducible_and_separates_branches(dual):
    n = 128
    sig = np.zeros((n, 2) if dual else n, dtype=complex)
    lo = np.ones(n)
    receiver = pdmCoherentReceiver if dual else coherentReceiver
    front_end = make_parameters(Fs=64e9)
    detector = make_parameters(Fs=64e9, seed=12, shotNoise=False, bandwidthLimitation=False)
    previous_rng = np.random.get_state()
    try:
        waveform = receiver(sig, lo, front_end, detector)
        np.testing.assert_array_equal(receiver(sig, lo, front_end, detector), waveform)
    finally:
        np.random.set_state(previous_rng)

    branches = np.column_stack((waveform.real, waveform.imag)).reshape(n, -1)
    for i in range(branches.shape[1]):
        assert np.any(branches[:, i] != 0)
        for j in range(i):
            assert not np.array_equal(branches[:, i], branches[:, j])
    assert detector.seed == 12
