"""Unequal-size captures must retain the documented signed lag convention."""
import numpy as np
import pytest

from optic.dsp.core import finddelay


@pytest.mark.parametrize("prefix, suffix", [(3, 0), (0, 5), (2, 4), (0, 0)])
def test_trimmed_capture_matches_known_lag_in_both_directions(prefix, suffix):
    # Uniquely maximizing peak; complex phase rotation tests magnitude-based
    # matching and the sign is known from the explicit zero padding.
    capture = np.array([1 + 1j, 3 + 2j, -2j, -1, 2 - 3j])
    padded = np.pad(capture, (prefix, suffix))
    assert finddelay(padded, 1j * capture) == prefix
    assert finddelay(1j * capture, padded) == -prefix


def test_one_sample_probe_points_to_correct_original_index():
    signal = np.array([0.25, 1.0, -9.0, 0.5, 0.0])
    assert finddelay(signal, np.array([1.0])) == 2
