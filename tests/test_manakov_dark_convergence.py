"""Convergence is well defined even when both optical polarizations are dark."""
import numpy as np
import pytest

from optic.models.channels import convergenceCondition, manakovSSF
from optic.utils import parameters


def test_zero_reference_distinguishes_no_change_from_new_signal():
    zero = np.zeros(4, dtype=complex)
    new = np.full(4, 0.1j)
    with np.errstate(divide="raise", invalid="raise"):
        assert convergenceCondition(zero, zero, zero, zero) == 0.0
        assert np.isposinf(convergenceCondition(zero, new, zero, zero))


@pytest.mark.parametrize("scale", [1.0, 1e-180, 1e180])
def test_relative_convergence_is_independent_of_field_scale(scale):
    x = np.array([1, 1j]) * scale
    y = np.array([1j, 2]) * scale
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        error = convergenceCondition(1.125 * x, 1.125 * y, x, y)
    assert error == pytest.approx(0.125)


@pytest.mark.parametrize("adaptive", [False, True])
def test_dark_unamplified_dual_pol_span_has_no_convergence_warning(adaptive, caplog):
    field = np.zeros((32, 2), dtype=np.complex128)
    config = parameters()
    config.Fs = 32e9
    config.Ltotal = config.Lspan = 1.0
    config.hz = 0.25
    config.maxIter = 2
    config.amp = None
    config.prgsBar = False
    config.nlprMethod = adaptive
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(manakovSSF(field, config), field)
    assert "target SSFM error tolerance" not in caplog.text
