"""Regression checks for known-label OOK eye statistics."""
import numpy as np
import pytest

from optic.comm.metrics import bert


@pytest.mark.parametrize(
    "space, mark, expected_ber, expected_q",
    [
        (0.25, 0.75, 0.0, np.inf),
        (0.75, 0.25, 1.0, -np.inf),
        (0.25, 0.25, 0.5, 0.0),
        # A floating-point midpoint can round to the high rail.
        (np.nextafter(0.5, 0.0), 0.5, 0.0, np.inf),
        # Repeated decimal levels can acquire a spurious nonzero sample std.
        (0.1, 0.2, 0.0, np.inf),
    ],
)
def test_bert_noise_free_levels(space, mark, expected_ber, expected_q):
    bits = np.tile([False, True], 7)
    received = np.where(bits, mark, space)
    with np.errstate(divide="raise", invalid="raise"):
        ber, q = bert(received, bits)
    assert ber == expected_ber
    assert q == expected_q


def test_bert_for_two_nonzero_variances():
    bits = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    received = np.array([0.75, 1.25, 0.75, 1.25, 1.0, 3.0, 1.0, 3.0])
    # Means 1 and 2, standard deviations 1/4 and 1, threshold 1.2.
    # Two false positives and two false negatives = 4/8 errors.
    ber, q = bert(received, bits)
    assert ber == 0.5
    assert q == pytest.approx(0.8)
