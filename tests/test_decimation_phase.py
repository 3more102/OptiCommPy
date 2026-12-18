"""A finite capture must not wrap discarded samples into its tail."""
from types import SimpleNamespace

import numpy as np
import pytest

from optic.dsp.core import decimate


@pytest.mark.parametrize("tail", [False, True])
def test_finite_capture_stays_on_each_modes_sampling_grid(tail):
    source = np.zeros((16, 2), dtype=np.complex64)
    source[3::4, 0] = [2j, -7j, 11j, -9j]
    source[2::4, 1] = [3, -2, 12, -11]
    source[1::4, 0] = 1
    source[::4, 1] = 2
    expected = np.column_stack((source[1::2, 0], source[::2, 1]))
    if tail:
        source = np.concatenate((source, [[1000j, 1000]]), axis=0).astype(np.complex64)
    actual = decimate(source, SimpleNamespace(SpSin=4, SpSout=2))
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.complex64


def test_equal_rate_is_identity_for_finite_vector():
    source = np.array([0, 2j, 0, -9j, 0, 12j])
    result = decimate(source, SimpleNamespace(SpSin=2, SpSout=2))
    np.testing.assert_array_equal(result, source)
    assert not np.shares_memory(result, source)


@pytest.mark.parametrize("sp_in,sp_out", [(3, 2), (2, 3), (2, 0)])
def test_ratio_must_be_a_positive_integer_decimation(sp_in, sp_out):
    with pytest.raises(ValueError, match="integer decimation ratio"):
        decimate(np.ones(12), SimpleNamespace(SpSin=sp_in, SpSout=sp_out))
