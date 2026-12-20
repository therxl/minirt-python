"""Луч с конечными координатами начала и единичным направлением."""

from dataclasses import dataclass
from math import isfinite

from minirt.math3d import add, normalize, scale
from minirt.scene import Vec3


@dataclass(frozen=True)
class Ray:
    origin: Vec3
    direction: Vec3

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in self.origin):
            raise ValueError("Координаты начала луча должны быть конечными числами")
        object.__setattr__(self, "direction", normalize(self.direction))

    def at(self, t: float) -> Vec3:
        """Найти точку на прямой луча. Допустимы отрицательные значения параметра."""
        if not isfinite(t):
            raise ValueError("Параметр луча должен быть конечным числом")
        point = add(self.origin, scale(self.direction, t))
        if not all(isfinite(x) for x in point):
            raise ValueError("Координаты точки на луче должны быть конечными числами")
        return point
