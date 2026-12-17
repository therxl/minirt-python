"""Image generation from camera rays and visible surfaces."""

import numpy as np
from numpy.typing import NDArray

from minirt.camera import PerspectiveCamera
from minirt.intersections import HitBatch, nearest_hits
from minirt.lighting import shade
from minirt.scene import Scene


def _trace(scene: Scene, width: int, height: int) -> tuple[HitBatch, NDArray[np.uint8]]:
    camera = PerspectiveCamera(scene.camera, width, height)
    directions = camera.ray_directions().reshape(-1, 3)
    hits = nearest_hits(scene.camera.position, directions, scene.objects)
    # Index -1 selects the background entry, including for an empty scene.
    palette = np.array(
        [obj.color for obj in scene.objects] + [(0, 0, 0)], dtype=np.uint8
    )
    return hits, palette[hits.object_index]


def render_flat(scene: Scene, width: int = 800, height: int = 600) -> NDArray[np.uint8]:
    """Show object colors on black, without lighting or shadows."""
    _, colors = _trace(scene, width, height)
    return colors.reshape(height, width, 3)


def render(
    scene: Scene, width: int = 800, height: int = 600, *, shadows: bool = True
) -> NDArray[np.uint8]:
    """Return a lit RGB frame. Set shadows=False to isolate the diffuse term."""
    hits, colors = _trace(scene, width, height)
    visible = hits.object_index >= 0
    if visible.any():
        colors[visible] = shade(
            scene,
            hits.point[visible],
            hits.normal[visible],
            colors[visible],
            shadows=shadows,
        )
    return colors.reshape(height, width, 3)
