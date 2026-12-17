from dataclasses import replace

import numpy as np
import pytest

from minirt.lighting import shade
from minirt.scene import (
    Ambient,
    Camera,
    Cylinder,
    Light,
    Plane,
    Scene,
    Shape,
    Sphere,
    Vec3,
)

WHITE = (255, 255, 255)
RGB = (200, 120, 40)
AMBIENT_RGB = (50, 30, 10)
POINT = np.array([[0.0, 0.0, 0.0]])
NORMAL = np.array([[0.0, 0.0, 1.0]])
COLORS = np.array([RGB], dtype=np.uint8)
SCENE = Scene(
    Ambient(0.25, WHITE),
    Camera((0, 0, 3), (0, 0, -1), 60),
    (Light((0, 0, 10), 0.75, WHITE),),
    (),
)


@pytest.mark.parametrize(
    "position,expected",
    [
        ((0, 0, 10), RGB),
        ((0, 0, 1), RGB),
        ((0, 0, 0.001), RGB),
        ((0, 0, 1e-6), RGB),
        ((3, 0, 4), (170, 102, 34)),
        ((1, 0, 0), AMBIENT_RGB),
        ((0, 0, -10), AMBIENT_RGB),
        ((0, 0, 0), AMBIENT_RGB),
    ],
)
def test_lambert_and_zero_distance(
    position: Vec3, expected: tuple[int, int, int]
) -> None:
    light = replace(SCENE.lights[0], position=position)
    scene = replace(SCENE, lights=(light,))
    with np.errstate(all="raise"):
        result = shade(scene, POINT, NORMAL, COLORS)
    np.testing.assert_array_equal(result, [expected])


@pytest.mark.parametrize(
    "shape",
    [
        Sphere((0, 0, 5), 1, WHITE),
        Plane((0, 0, 2), (0, 0, 1), WHITE),
        Cylinder((0, 0, 5), (0, 1, 0), 1, 2, WHITE),
        Cylinder((0, 0, 5), (0, 0, 1), 1, 2, WHITE),
    ],
)
def test_blocker_removes_only_diffuse_light(shape: Shape) -> None:
    scene = replace(SCENE, objects=(shape,))
    shadow = shade(scene, POINT, NORMAL, COLORS)
    lit = shade(scene, POINT, NORMAL, COLORS, shadows=False)
    np.testing.assert_array_equal(shadow, [AMBIENT_RGB])
    np.testing.assert_array_equal(lit, [RGB])


@pytest.mark.parametrize(
    "shape",
    [
        Plane((0, 0, 10), (0, 0, 1), WHITE),
        Plane((0, 0, 11), (0, 0, 1), WHITE),
        Sphere((0, 0, 13), 1, WHITE),
        Sphere((0, 0, -1), 1, WHITE),
        Plane((0, 0, 0), (0, 0, 1), WHITE),
    ],
)
def test_only_blockers_strictly_between_surface_and_light_count(shape: Shape) -> None:
    scene = replace(SCENE, objects=(shape,))
    np.testing.assert_array_equal(shade(scene, POINT, NORMAL, COLORS), [RGB])


def test_batch_keeps_shadows_separate() -> None:
    scene = replace(SCENE, objects=(Sphere((0, 0, 5), 0.5, WHITE),))
    points = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 2.0], [0.0, 0.0, 11.0]])
    normals = np.repeat(NORMAL, 3, axis=0)
    colors = np.repeat(COLORS, 3, axis=0)
    np.testing.assert_array_equal(
        shade(scene, points, normals, colors),
        [AMBIENT_RGB, (170, 102, 34), AMBIENT_RGB],
    )


def test_channel_multiplication_and_clamping() -> None:
    scene = replace(
        SCENE,
        ambient=Ambient(1, (255, 0, 0)),
        lights=(Light((0, 0, 10), 1, (255, 255, 0)),),
    )
    np.testing.assert_array_equal(shade(scene, POINT, NORMAL, COLORS), [[255, 120, 0]])


def test_dark_scene() -> None:
    scene = replace(
        SCENE,
        ambient=Ambient(0, WHITE),
        lights=(Light((0, 0, 10), 0, WHITE),),
    )
    np.testing.assert_array_equal(shade(scene, POINT, NORMAL, COLORS), [[0, 0, 0]])


def test_oblique_rays_stop_exactly_at_light_plane() -> None:
    points = np.zeros((1000, 3))
    points[:, 0] = np.linspace(0.0, 20.0, len(points))
    normals = np.repeat(NORMAL, len(points), axis=0)
    colors = np.repeat(COLORS, len(points), axis=0)
    through_light = Plane((0, 0, 10), (0, 0, 1), WHITE)
    scene = replace(SCENE, objects=(through_light,))
    np.testing.assert_array_equal(
        shade(scene, points, normals, colors),
        shade(scene, points, normals, colors, shadows=False),
    )
    before_light = replace(through_light, point=(0, 0, 10 - 1e-8))
    scene = replace(SCENE, objects=(before_light,))
    np.testing.assert_array_equal(
        shade(scene, points, normals, colors), np.tile(AMBIENT_RGB, (len(points), 1))
    )
