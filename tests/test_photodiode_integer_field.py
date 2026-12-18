"""Square optical fields without input-dtype integer wraparound."""
import numpy as np
import pytest

from optic.models.devices import photodiode
from optic.utils import parameters


@pytest.mark.parametrize("field", [
    np.array([100, -128, 0], dtype=np.int8),
    np.array([255, 128, 0], dtype=np.uint8),
    np.array([[30000, -30000], [-32768, 1000]], dtype=np.int16),
    np.array([2**40, -2**40], dtype=np.int64),
])
def test_ideal_detector_matches_floating_power_for_integer_fields(field):
    config = parameters()
    config.ideal = True
    config.R = 0.5
    expected = np.square(np.asarray(field, dtype=np.float64))
    if field.ndim == 2:
        expected = expected.sum(axis=1)
    np.testing.assert_array_equal(photodiode(field, config), 0.5 * expected)


def test_ideal_complex_detector_keeps_float32_path():
    config = parameters()
    config.ideal = True
    field = np.array([3+4j, -2+1j], dtype=np.complex64)
    result = photodiode(field, config)
    np.testing.assert_array_equal(result, [25, 5])
    assert result.dtype == np.float32
