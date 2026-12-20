"""Поиск ближайших пересечений лучей с объектами сцены."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, inf

import numpy as np
from numpy.typing import ArrayLike, NDArray

from minirt.ray import Ray
from minirt.scene import Cylinder, Plane, Shape, Sphere, Vec3

EPSILON = 1e-4
_PARALLEL = 1e-12
Vectors = NDArray[np.float64]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Hit:
    """Точка на поверхности с единичной нормалью, направленной навстречу лучу."""

    t: float
    point: Vec3
    normal: Vec3
    shape: Shape


@dataclass(frozen=True)
class HitBatch:
    """При промахе t=inf, object_index=-1, координаты точки и нормали нулевые."""

    t: Vectors
    point: Vectors
    normal: Vectors
    object_index: NDArray[np.intp]


def _dot(a: Vectors, b: Vectors) -> Vectors:
    result: Vectors = np.einsum("ij,ij->i", a, b)
    return result


def _length(v: Vectors) -> Vectors:
    """Вычислить длины векторов без возведения их координат в квадрат."""
    return np.hypot(np.hypot(v[:, 0], v[:, 1]), v[:, 2])


def _radial_roots(
    offset: Vectors, direction: Vectors, radius: float
) -> tuple[Vectors, Vectors, Mask]:
    """Решить уравнение |offset + t * direction| = radius, в том числе для проекций."""
    a = _dot(direction, direction)
    moving = a > _PARALLEL**2
    safe_a = np.where(moving, a, 1.0)
    # Начинаем с ближайшей к центру точки прямой. Для далёкой маленькой
    # сферы так удаётся избежать потери точности при вычитании больших чисел.
    middle = -_dot(offset, direction) / safe_a
    closest = offset + middle[:, None] * direction
    distance = _length(closest)
    valid = moving & (distance <= radius * (1 + 1e-14))
    # Разложение разности квадратов на множители сохраняет точность при малом радиусе.
    gap = np.maximum(radius - distance, 0.0)
    half = np.sqrt(gap) * np.sqrt(radius + distance) / np.sqrt(safe_a)
    return middle - half, middle + half, valid


def _sphere(origins: Vectors, directions: Vectors, shape: Sphere) -> Vectors:
    near, far, valid = _radial_roots(origins - shape.center, directions, shape.radius)
    t = np.where(near > EPSILON, near, far)
    return np.where(valid & (t > EPSILON), t, inf)


def _plane(origins: Vectors, directions: Vectors, shape: Plane) -> Vectors:
    normal = np.asarray(shape.normal, dtype=np.float64)
    denom = np.einsum("ij,j->i", directions, normal)
    numer = np.einsum("ij,j->i", shape.point - origins, normal)
    t = np.full(len(directions), inf)
    np.divide(numer, denom, out=t, where=np.abs(denom) > _PARALLEL)
    return np.where(t > EPSILON, t, inf)


def _cylinder(
    origins: Vectors, directions: Vectors, shape: Cylinder
) -> tuple[Vectors, Vectors]:
    """Найти расстояние и тип поверхности (0 — боковая стенка, ±1 — крышки)."""
    axis = np.asarray(shape.axis, dtype=np.float64)
    half_height = shape.height / 2
    offset = origins - shape.center
    height = np.einsum("ij,j->i", offset, axis)
    slope = np.einsum("ij,j->i", directions, axis)
    radial = offset - height[:, None] * axis
    velocity = directions - slope[:, None] * axis

    near, far, valid = _radial_roots(radial, velocity, shape.radius)
    best = np.full(len(directions), inf)
    surface = np.zeros(len(directions))
    for t in (near, far):
        inside = np.abs(height + t * slope) <= half_height
        use = valid & inside & (t > EPSILON) & (t < best)
        best[use] = t[use]

    # Проверяем крышки отдельно. Луч вдоль оси не пересекает боковую стенку.
    crossing = np.abs(slope) > _PARALLEL
    for sign in (-1, 1):
        t = np.zeros(len(directions))
        np.divide(sign * half_height - height, slope, out=t, where=crossing)
        delta = radial + t[:, None] * velocity
        inside = _length(delta) <= shape.radius * (1 + 1e-14)
        use = crossing & inside & (t > EPSILON) & (t < best)
        best[use] = t[use]
        surface[use] = sign
    return best, surface


def _normals(
    shape: Sphere | Cylinder, points: Vectors, surface: Vectors, directions: Vectors
) -> Vectors:
    normals = points - shape.center
    if isinstance(shape, Cylinder):
        axis = np.asarray(shape.axis, dtype=np.float64)
        axial = np.einsum("ij,j->i", normals, axis)
        normals -= axial[:, None] * axis
        caps = surface != 0
        normals[caps] = surface[caps, None] * axis
    # При очень малом радиусе точка может округлиться до центра или оси.
    # Тогда восстанавливаем нормаль по радиальной составляющей направления луча.
    lengths = _length(normals)
    collapsed = lengths == 0
    if collapsed.any():
        fallback = -directions[collapsed]
        if isinstance(shape, Cylinder):
            fallback -= (fallback @ axis)[:, None] * axis
        normals[collapsed] = fallback
        lengths[collapsed] = _length(fallback)
    normals /= lengths[:, None]
    return normals


def _prepare_rays(
    origins: ArrayLike, directions: ArrayLike, max_distance: ArrayLike
) -> tuple[Vectors, Vectors, Vectors]:
    d = np.asarray(directions, dtype=np.float64)
    o = np.asarray(origins, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("Ожидается массив направлений размерности (N, 3)")
    if o.shape not in ((3,), (1, 3), d.shape) or not np.isfinite(o).all():
        raise ValueError(
            "Нужны конечные координаты начал лучей размерности (3,), (1, 3) или (N, 3)"
        )
    if not np.allclose(_dot(d, d), 1.0, atol=1e-10, rtol=0):
        raise ValueError(
            "Векторы направлений должны быть единичными и иметь конечные координаты"
        )
    o = np.broadcast_to(o, d.shape)
    limit = np.broadcast_to(np.asarray(max_distance, dtype=np.float64), (len(d),))
    if np.isnan(limit).any() or (limit < 0).any():
        raise ValueError("Предельные расстояния должны быть неотрицательными")

    return o, d, limit


def _candidates(
    origins: Vectors, directions: Vectors, shape: Shape
) -> slice | NDArray[np.intp]:
    """Отсеять только лучи, которые заведомо пройдут мимо ограничивающей сферы."""
    if isinstance(shape, Plane) or len(directions) < 64:
        return slice(None)
    radius = shape.radius
    if isinstance(shape, Cylinder):
        radius = hypot(radius, shape.height * 0.5)
    # Первичные лучи выходят из одной точки. Для смещения достаточно одной строки.
    origin = origins[:1] if origins.strides[0] == 0 else origins
    delta = shape.center - origin
    # Для попадания при единичном D нужно |delta|² <= r² + max(delta·D, 0)².
    # Учитываем погрешность нормировки. При переполнении оставляем луч
    # для точной проверки пересечения.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        along = np.maximum(_dot(delta, directions), 0.0)
        bound = (radius * radius + along * along) * (1.0 + 1e-9)
        squared = _dot(delta, delta)
        possible = ~(squared > bound) | ~np.isfinite(squared)
    return np.flatnonzero(possible)


def _distances(
    origins: Vectors, directions: Vectors, shape: Shape
) -> tuple[Vectors, Vectors | None]:
    if isinstance(shape, Plane):
        return _plane(origins, directions, shape), None
    if isinstance(shape, Sphere):
        return _sphere(origins, directions, shape), None
    return _cylinder(origins, directions, shape)


def occluded(
    origins: ArrayLike,
    directions: ArrayLike,
    objects: Sequence[Shape],
    *,
    max_distance: ArrayLike,
) -> Mask:
    """Проверить путь до источника без вычисления точек попадания и нормалей."""
    o, d, limit = _prepare_rays(origins, directions, max_distance)
    blocked = np.zeros(len(d), dtype=np.bool_)
    for shape in objects:
        indices = _candidates(o, d, shape)
        if isinstance(indices, np.ndarray) and not indices.size:
            continue
        t, _ = _distances(o[indices], d[indices], shape)
        blocked[indices] |= t < limit[indices]
        if blocked.all():
            break
    return blocked


def nearest_hits(
    origins: ArrayLike,
    directions: ArrayLike,
    objects: Sequence[Shape],
    *,
    max_distance: ArrayLike = inf,
) -> HitBatch:
    """Проследить N лучей из общей точки или из N разных точек.

    Верхняя граница не включается. У каждого теневого луча она может быть своей.
    При равных расстояниях выбирается первый объект по порядку в файле сцены.
    """
    o, d, limit = _prepare_rays(origins, directions, max_distance)
    best = np.full(len(d), inf)
    index = np.full(len(d), -1, dtype=np.intp)
    surface = np.zeros(len(d))
    for i, shape in enumerate(objects):
        indices = _candidates(o, d, shape)
        if isinstance(indices, np.ndarray) and not indices.size:
            continue
        t, part = _distances(o[indices], d[indices], shape)
        closer = (t < limit[indices]) & (t < best[indices])
        rows = closer if isinstance(indices, slice) else indices[closer]
        best[rows] = t[closer]
        index[rows] = i
        if part is not None:
            surface[rows] = part[closer]

    # Считаем только видимые точки, чтобы не умножать бесконечность на ноль.
    points = np.zeros_like(d)
    normals = np.zeros_like(d)
    hit = index >= 0
    points[hit] = o[hit] + best[hit, None] * d[hit]
    for i, shape in enumerate(objects):
        visible = index == i
        if isinstance(shape, Plane):
            normals[visible] = shape.normal
        elif visible.any():
            normals[visible] = _normals(
                shape, points[visible], surface[visible], d[visible]
            )
    normals[_dot(d, normals) > 0] *= -1
    return HitBatch(best, points, normals, index)


def _vec3(v: Vectors) -> Vec3:
    return float(v[0]), float(v[1]), float(v[2])


def nearest_hit(
    ray: Ray, objects: Sequence[Shape], *, max_distance: float = inf
) -> Hit | None:
    """Проследить один луч по тем же правилам, что и при расчёте группы лучей."""
    hits = nearest_hits(ray.origin, [ray.direction], objects, max_distance=max_distance)
    i = hits.object_index[0]
    if i < 0:
        return None
    return Hit(
        float(hits.t[0]), _vec3(hits.point[0]), _vec3(hits.normal[0]), objects[i]
    )


def intersect(ray: Ray, shape: Shape) -> Hit | None:
    """Найти первое пересечение с объектом по направлению луча."""
    return nearest_hit(ray, (shape,))
