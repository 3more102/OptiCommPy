import numpy as np
import pytest

from optic.models.devices import pbs


@pytest.mark.parametrize("shape", [(7,), (7, 1), (7, 2)])
@pytest.mark.parametrize("angle", [0.0, np.pi / 4, -np.pi / 3])
def test_pbs_preserves_polarization_and_sample_axes(shape, angle):
    field = (1 + 2j) * np.arange(1, np.prod(shape) + 1).reshape(shape)
    original = field.copy()
    x = field.reshape(7, -1)[:, 0]
    y = field[:, 1] if shape == (7, 2) else np.zeros_like(x)

    ex, ey = pbs(field, angle)
    np.testing.assert_allclose(ex, x * np.cos(angle) + y * np.sin(angle))
    np.testing.assert_allclose(ey, -x * np.sin(angle) + y * np.cos(angle))
    np.testing.assert_allclose(np.abs(ex)**2 + np.abs(ey)**2, np.abs(x)**2 + np.abs(y)**2)
    np.testing.assert_array_equal(field, original)
    assert ex.shape == ey.shape == (7,)


@pytest.mark.parametrize("shape", [(), (5, 0), (5, 3), (5, 2, 2)])
def test_pbs_rejects_invalid_field_shapes(shape):
    with pytest.raises(ValueError, match="polarization"):
        pbs(np.ones(shape))
