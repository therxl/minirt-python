"""Ambient light, Lambertian reflection and visibility of the first point light."""

import numpy as np
from numpy.typing import NDArray

from minirt.intersections import EPSILON, nearest_hits
from minirt.scene import Scene, Vec3

SHADOW_BIAS = 1e-3


def _lengths(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.hypot(np.hypot(vectors[:, 0], vectors[:, 1]), vectors[:, 2])


def _blocked(
    scene: Scene,
    origins: NDArray[np.float64],
    light_position: Vec3,
) -> NDArray[np.bool_]:
    """Test only the segment from each displaced origin to the light."""
    delta = light_position - origins
    distance = _lengths(delta)
    # Intersections closer than EPSILON are excluded by the ray tracer.
    valid = distance > EPSILON
    blocked = np.zeros(len(origins), dtype=np.bool_)
    if valid.any():
        # An oblique intersection exactly at the light can round just inside
        # the segment. Allow for floating-point error at the endpoint only.
        limit = distance[valid] * (1.0 - 8 * np.finfo(np.float64).eps)
        hits = nearest_hits(
            origins[valid],
            delta[valid] / distance[valid, None],
            scene.objects,
            max_distance=limit,
        )
        blocked[valid] = hits.object_index >= 0
    return blocked


def shade(
    scene: Scene,
    points: NDArray[np.float64],
    normals: NDArray[np.float64],
    colors: NDArray[np.uint8],
    *,
    shadows: bool = True,
) -> NDArray[np.uint8]:
    """Shade rows of surface points with unit, view-facing normals and RGB colors."""
    ambient = scene.ambient
    light = scene.lights[0]
    illumination = ambient.ratio * np.asarray(ambient.color, dtype=np.float64) / 255.0
    rgb = colors * illumination

    if light.ratio > 0 and len(points):
        delta = light.position - points
        distance = _lengths(delta)
        projection = np.einsum("ij,ij->i", normals, delta)
        # A grazing, rear-facing or coincident light adds no diffuse term.
        front = (projection > 0) & (distance > 0)
        weights = np.zeros(len(points))
        np.divide(projection, distance, out=weights, where=front)
        np.minimum(weights, 1.0, out=weights)

        if shadows and front.any():
            # Never shift past a nearby source. The Lambert cosine above
            # uses the original surface point, independently of this bias.
            shift = np.minimum(SHADOW_BIAS, 0.5 * projection[front])
            origins = points[front] + shift[:, None] * normals[front]
            blocked = _blocked(scene, origins, light.position)
            weights[front] *= ~blocked

        intensity = light.ratio * np.asarray(light.color, dtype=np.float64) / 255.0
        rgb += colors * weights[:, None] * intensity

    return np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
