"""Multimode symbol synchronization uses the chosen TX/RX phase pair."""

import numpy as np
import pytest

from optic.dsp.core import symbolSync


@pytest.mark.parametrize(
    "mapping, rotations, delays",
    [
        ([0, 1], [1j, -1], [5, -4]),
        ([1, 0], [1j, -1], [5, -4]),
        ([2, 0, 1], [-1j, 1j, -1], [-3, 7, 0]),
        ([1, 2, 3, 0], [-1, -1j, 1j, 1], [0, 1, -2, 3]),
    ],
)
def test_real_symbol_sync_uses_phase_of_matched_pair(mapping, rotations, delays):
    rng = np.random.default_rng(247)
    shape = (1024, len(mapping))
    tx = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    original = tx.copy()
    rx = np.column_stack(
        [
            rotation * np.roll(tx[:, source], delay)
            for source, rotation, delay in zip(mapping, rotations, delays)
        ]
    )

    synchronized = symbolSync(rx, tx, 1, mode="real")

    np.testing.assert_array_equal(synchronized, rx)
    np.testing.assert_array_equal(tx, original)
