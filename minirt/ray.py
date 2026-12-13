"""A ray with a finite origin and a normalized direction."""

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
            raise ValueError("Origin must be finite")
        object.__setattr__(self, "direction", normalize(self.direction))

    def at(self, t: float) -> Vec3:
        """Evaluate the supporting line; negative parameters are allowed."""
        if not isfinite(t):
            raise ValueError("Ray parameter must be finite")
        point = add(self.origin, scale(self.direction, t))
        if not all(isfinite(x) for x in point):
            raise ValueError("Ray point must be finite")
        return point
