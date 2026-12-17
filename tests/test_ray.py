from dataclasses import FrozenInstanceError

import pytest

from minirt.ray import Ray
from minirt.scene import Vec3


def test_direction_normalized() -> None:
    assert Ray((0, 0, 0), (0, 0, 5)).direction == (0, 0, 1)


@pytest.mark.parametrize(
    "t, expected", [(0, (1, 2, 3)), (2, (1, 2, 5)), (-2, (1, 2, 1))]
)
def test_at(t: float, expected: Vec3) -> None:
    assert Ray((1, 2, 3), (0, 0, 5)).at(t) == expected


@pytest.mark.parametrize(
    "direction", [(0, 0, 0), (float("nan"), 0, 1), (float("inf"), 0, 1)]
)
def test_invalid_direction(direction: Vec3) -> None:
    with pytest.raises(ValueError):
        Ray((0, 0, 0), direction)


def test_invalid_origin() -> None:
    with pytest.raises(ValueError):
        Ray((float("inf"), 0, 0), (1, 0, 0))


@pytest.mark.parametrize("t", [float("nan"), float("inf"), -float("inf")])
def test_invalid_parameter(t: float) -> None:
    with pytest.raises(ValueError):
        Ray((0, 0, 0), (1, 0, 0)).at(t)


def test_point_overflow() -> None:
    with pytest.raises(ValueError):
        Ray((1.7e308, 0, 0), (1, 0, 0)).at(1.7e308)


def test_frozen_ray() -> None:
    ray = Ray((0, 0, 0), (1, 0, 0))
    with pytest.raises(FrozenInstanceError):
        ray.origin = (1, 2, 3)  # type: ignore[misc]
