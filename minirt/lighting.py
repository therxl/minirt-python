"""Фоновый свет, отражение по Ламберту и видимость первого источника света."""

import numpy as np
from numpy.typing import NDArray

from minirt.intersections import EPSILON, occluded
from minirt.scene import Scene, Vec3

SHADOW_BIAS = 1e-3


def _lengths(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.hypot(np.hypot(vectors[:, 0], vectors[:, 1]), vectors[:, 2])


def _blocked(
    scene: Scene,
    origins: NDArray[np.float64],
    light_position: Vec3,
) -> NDArray[np.bool_]:
    """Проверить только отрезок от смещённого начала луча до источника."""
    delta = light_position - origins
    distance = _lengths(delta)
    # Пересечения на расстоянии до EPSILON не учитываются.
    valid = distance > EPSILON
    blocked = np.zeros(len(origins), dtype=np.bool_)
    if valid.any():
        # При косом падении луча пересечение на самом источнике из-за округления
        # может оказаться внутри отрезка. Вносим поправку только на его конце.
        limit = distance[valid] * (1.0 - 8 * np.finfo(np.float64).eps)
        blocked[valid] = occluded(
            origins[valid],
            delta[valid] / distance[valid, None],
            scene.objects,
            max_distance=limit,
        )
    return blocked


def shade(
    scene: Scene,
    points: NDArray[np.float64],
    normals: NDArray[np.float64],
    colors: NDArray[np.uint8],
    *,
    shadows: bool = True,
) -> NDArray[np.uint8]:
    """Рассчитать цвет точек по исходным цветам RGB и нормалям, обращённым к камере."""
    ambient = scene.ambient
    light = scene.lights[0]
    illumination = ambient.ratio * np.asarray(ambient.color, dtype=np.float64) / 255.0
    rgb = colors * illumination

    if light.ratio > 0 and len(points):
        delta = light.position - points
        distance = _lengths(delta)
        projection = np.einsum("ij,ij->i", normals, delta)
        # Свет по касательной, с обратной стороны или из самой точки не даёт вклада.
        front = (projection > 0) & (distance > 0)
        weights = np.zeros(len(points))
        np.divide(projection, distance, out=weights, where=front)
        np.minimum(weights, 1.0, out=weights)

        if shadows and front.any():
            # Смещение не должно перескочить через источник. Косинус угла падения
            # вычисляем в исходной точке поверхности.
            shift = np.minimum(SHADOW_BIAS, 0.5 * projection[front])
            origins = points[front] + shift[:, None] * normals[front]
            blocked = _blocked(scene, origins, light.position)
            weights[front] *= ~blocked

        intensity = light.ratio * np.asarray(light.color, dtype=np.float64) / 255.0
        rgb += colors * weights[:, None] * intensity

    return np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
