from dataclasses import FrozenInstanceError

import pytest

from minirt.scene import Sphere


def test_frozen_sphere() -> None:
    sphere = Sphere((0, 0, 0), 1, (255, 0, 0))

    with pytest.raises(FrozenInstanceError):
        sphere.radius = 2  # type: ignore[misc]
