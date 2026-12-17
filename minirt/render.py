"""Image generation from camera rays and visible surfaces."""

import numpy as np
from numpy.typing import NDArray

from minirt.camera import PerspectiveCamera
from minirt.intersections import nearest_hits
from minirt.scene import Scene


def render_flat(scene: Scene, width: int = 800, height: int = 600) -> NDArray[np.uint8]:
    """Show object colors on black, without lighting or shadows."""
    camera = PerspectiveCamera(scene.camera, width, height)
    directions = camera.ray_directions().reshape(-1, 3)
    hits = nearest_hits(scene.camera.position, directions, scene.objects)
    # Index -1 selects the background entry, including for an empty scene.
    palette = np.array(
        [obj.color for obj in scene.objects] + [(0, 0, 0)], dtype=np.uint8
    )
    return palette[hits.object_index].reshape(height, width, 3)
