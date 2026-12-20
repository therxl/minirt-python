import pytest

from minirt.math3d import add, cross, distance, dot, length, normalize, scale, subtract
from minirt.scene import Vec3


def test_add() -> None:
    assert add((1, 2, 3), (4, -2, 0)) == (5, 0, 3)


def test_subtract() -> None:
    assert subtract((1, 2, 3), (4, -2, 0)) == (-3, 4, 3)


def test_scale() -> None:
    assert scale((1, -2, 3), -2) == (-2, 4, -6)


def test_dot() -> None:
    assert dot((1, 2, 3), (4, -2, 1)) == 3
    assert dot((1, 0, 0), (0, 1, 0)) == 0


def test_cross() -> None:
    assert cross((1, 0, 0), (0, 1, 0)) == (0, 0, 1)
    assert cross((0, 1, 0), (1, 0, 0)) == (0, 0, -1)
    assert cross((1, 2, 3), (2, 4, 6)) == (0, 0, 0)


def test_length() -> None:
    assert length((3, 4, 12)) == 13
    assert length((0, 0, 0)) == 0


def test_distance() -> None:
    assert distance((1, 2, 3), (4, 6, 3)) == 5


@pytest.mark.parametrize(
    "v", [(3, 4, 0), (5e-324, 5e-324, 0), (1.7e308, 1.7e308, 0), (-1, 0, 0)]
)
def test_normalize(v: Vec3) -> None:
    assert length(normalize(v)) == pytest.approx(1)


@pytest.mark.parametrize("v", [(0, 0, 0), (float("nan"), 0, 0), (float("inf"), 0, 0)])
def test_invalid_direction(v: Vec3) -> None:
    with pytest.raises(ValueError):
        normalize(v)
