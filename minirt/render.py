"""Render horizontal bands in one fixed camera projection."""

import numpy as np
from numpy.typing import NDArray

from minirt.camera import PerspectiveCamera
from minirt.intersections import nearest_hits
from minirt.lighting import shade
from minirt.scene import Scene

# Keep ray, intersection and shadow arrays bounded to a few rows at high resolution.
_BATCH_PIXELS = 16_384


def _render(
    scene: Scene, width: int, height: int, *, lighting: bool, shadows: bool
) -> NDArray[np.uint8]:
    camera = PerspectiveCamera(scene.camera, width, height)
    frame = np.empty((height, width, 3), dtype=np.uint8)
    # An index of -1 selects black even if the scene has no objects.
    palette = np.array(
        [obj.color for obj in scene.objects] + [(0, 0, 0)], dtype=np.uint8
    )
    rows = max(1, _BATCH_PIXELS // width)
    for start in range(0, height, rows):
        stop = min(start + rows, height)
        directions = camera.ray_directions(start, stop).reshape(-1, 3)
        hits = nearest_hits(scene.camera.position, directions, scene.objects)
        colors = palette[hits.object_index]
        if lighting:
            visible = hits.object_index >= 0
            if visible.any():
                colors[visible] = shade(
                    scene,
                    hits.point[visible],
                    hits.normal[visible],
                    colors[visible],
                    shadows=shadows,
                )
        frame[start:stop] = colors.reshape(stop - start, width, 3)
    return frame


def render_flat(scene: Scene, width: int = 800, height: int = 600) -> NDArray[np.uint8]:
    """Show object colors on black, without lighting or shadows."""
    return _render(scene, width, height, lighting=False, shadows=False)


def render(
    scene: Scene, width: int = 800, height: int = 600, *, shadows: bool = True
) -> NDArray[np.uint8]:
    """Return a lit RGB frame. Set shadows=False to skip shadow rays."""
    return _render(scene, width, height, lighting=True, shadows=shadows)
