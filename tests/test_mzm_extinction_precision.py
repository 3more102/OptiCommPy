"""Stable MZM transfer for high, but finite extinction ratios."""
import numpy as np
import pytest

from optic.dsp.core import calcMZM


@pytest.mark.parametrize("er_db", [0.0, 30.0, 200.0, 400.0, 4000.0, np.inf])
def test_mzm_at_peak_and_null_matches_extinction_field_ratio(er_db):
    # At theta=0 and pi/2 the real and imaginary field coefficients
    # can be measured separately, without the floating-point cos(pi/2) term.
    result = calcMZM(1.0, 2.0, np.array([0.0, 2.0]), 0.0, er_db)
    field_ratio = 10.0 ** (-er_db / 20.0)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[1].imag / result[0].real, field_ratio,
                               rtol=2e-14, atol=0)
    np.testing.assert_allclose(result[0].real**2 + result[1].imag**2, 1.0)


def test_signed_db_retains_original_extinction_convention():
    args = (0.5 - 0.3j, 2.0, np.array([-1.0, 0.25, 2.0]), 0.5)
    np.testing.assert_allclose(calcMZM(*args, -30.0), calcMZM(*args, 30.0))
