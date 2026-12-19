"""Regression checks for confident Gray-mapped soft symbols."""

import math

import numpy as np
import pytest

from optic.comm.modulation import softMapper


@pytest.mark.parametrize("llr", [-30.0, 30.0, -60.0, 60.0, 0.0])
def test_bpsk_variance_matches_analytic_posterior(llr):
    _, var = softMapper(np.array([llr]), 2, "psk")
    # Unit-energy antipodal constellation: Var = 4 * p * (1 - p).
    small_odds = math.exp(-abs(llr))
    expected = 4 * small_odds / (1 + small_odds) ** 2
    np.testing.assert_allclose(var, [expected], rtol=2e-6, atol=0)


@pytest.mark.parametrize("readonly", [False, True])
def test_soft_mapper_keeps_reusable_extrinsic_llrs(readonly):
    llr = np.array([400.0, -400.0, np.inf, -np.inf])
    before = llr.copy()
    llr.flags.writeable = not readonly
    mean, var = softMapper(llr, 4, "qam")
    np.testing.assert_array_equal(llr, before)
    np.testing.assert_allclose(np.abs(mean), [1, 1])
    np.testing.assert_array_equal(var, [0, 0])
