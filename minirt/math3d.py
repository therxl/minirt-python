"""Операции над трёхмерными векторами сцены."""

from math import hypot, isfinite

from minirt.scene import Vec3


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def subtract(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(v: Vec3, factor: float) -> Vec3:
    return (v[0] * factor, v[1] * factor, v[2] * factor)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def length(v: Vec3) -> float:
    return hypot(*v)


def distance(a: Vec3, b: Vec3) -> float:
    return length(subtract(a, b))


def normalize(v: Vec3) -> Vec3:
    """Нормировать ненулевой вектор с конечными координатами."""
    if not all(isfinite(x) for x in v):
        raise ValueError("Компоненты направления должны быть конечными числами")
    m = max(abs(x) for x in v)
    if m == 0:
        raise ValueError("Направление нельзя задавать нулевым вектором")
    scaled = (v[0] / m, v[1] / m, v[2] / m)
    return scale(scaled, 1 / length(scaled))
