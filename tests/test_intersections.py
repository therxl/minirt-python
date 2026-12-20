from math import inf, sqrt
from pathlib import Path

import numpy as np
import pytest

from minirt.camera import PerspectiveCamera
from minirt.intersections import EPSILON, intersect, nearest_hit, nearest_hits
from minirt.math3d import dot, length, normalize
from minirt.parser import parse_scene_file
from minirt.ray import Ray
from minirt.scene import Cylinder, Plane, Shape, Sphere, Vec3

WHITE = (255, 255, 255)
ORIGIN = (0, 0, 0)
X = (1, 0, 0)
Y = (0, 1, 0)
Z = (0, 0, 1)
FORWARD = Ray(ORIGIN, Z)
SPHERE = Sphere((0, 0, 5), 1, WHITE)
PLANE = Plane((0, 0, 3), Z, WHITE)
CYLINDER = Cylinder((0, 0, 5), Y, 1, 4, WHITE)
SCENES = Path(__file__).resolve().parents[1] / "scenes"


def check_hit(ray: Ray, shape: Shape, t: float, normal: Vec3) -> None:
    hit = intersect(ray, shape)
    assert hit is not None
    assert hit.shape is shape
    assert hit.t == pytest.approx(t)
    assert hit.point == pytest.approx(ray.at(t))
    assert hit.normal == pytest.approx(normal)
    assert length(hit.normal) == pytest.approx(1)
    assert dot(ray.direction, hit.normal) <= 1e-12


@pytest.mark.parametrize(
    "origin, t, normal",
    [
        (ORIGIN, 4, (0, 0, -1)),
        ((0, 0, 5), 1, (0, 0, -1)),
        ((0, 0, 4), 2, (0, 0, -1)),
        ((1, 0, 0), 5, X),
        ((0.6, 0, 0), 4.2, (0.6, 0, -0.8)),
    ],
)
def test_sphere(origin: Vec3, t: float, normal: Vec3) -> None:
    check_hit(Ray(origin, Z), SPHERE, t, normal)


def test_distant_sphere_keeps_radius() -> None:
    check_hit(FORWARD, Sphere((0, 0, 1e9), 1, WHITE), 1e9 - 1, (0, 0, -1))
    hit = intersect(FORWARD, Sphere((0, 0, 1e9), 1, WHITE))
    assert hit is not None and hit.t == 1e9 - 1


@pytest.mark.parametrize("origin", [(2, 0, 0), (0, 0, 6), (0, 0, 7)])
def test_sphere_miss_or_behind(origin: Vec3) -> None:
    assert intersect(Ray(origin, Z), SPHERE) is None


def test_plane_from_both_sides() -> None:
    check_hit(FORWARD, PLANE, 3, (0, 0, -1))
    check_hit(Ray((0, 0, 4), (0, 0, -1)), PLANE, 1, Z)


@pytest.mark.parametrize(
    "ray",
    [Ray(ORIGIN, X), Ray((0, 0, 3), X), Ray((0, 0, 4), Z), Ray(ORIGIN, (1, 0, 1e-14))],
)
def test_plane_parallel_or_behind(ray: Ray) -> None:
    assert intersect(ray, PLANE) is None


@pytest.mark.parametrize("z", [0.0, EPSILON / 2, EPSILON])
def test_exclude_self_intersection(z: float) -> None:
    assert intersect(FORWARD, Plane((0, 0, z), Z, WHITE)) is None


@pytest.mark.parametrize(
    "origin, direction, t, normal",
    [
        (ORIGIN, Z, 4, (0, 0, -1)),
        ((0, 0, 5), X, 1, (-1, 0, 0)),
        ((0, 0, 4), Z, 2, (0, 0, -1)),
        ((1, 0, 0), Z, 5, X),
        ((0, 4, 5), (0, -1, 0), 2, Y),
        ((0, -3, 5), Y, 1, (0, -1, 0)),
        ((0, 0, 5), Y, 2, (0, -1, 0)),
        ((0, 2, 5), (0, -1, 0), 4, Y),
        ((0, 4, 3), (0, -4, 3), 2.5, Y),
        ((1, -3, 5), Y, 1, (0, -1, 0)),
    ],
)
def test_cylinder(origin: Vec3, direction: Vec3, t: float, normal: Vec3) -> None:
    check_hit(Ray(origin, direction), CYLINDER, t, normal)


@pytest.mark.parametrize(
    "ray",
    [
        Ray((0, 2.1, 0), Z),
        Ray((0, -2.1, 0), Z),
        Ray((1.01, -3, 5), Y),
        Ray((0, 5, 5), Y),
        Ray((0, 0, 6), Z),
        Ray((2, 0, 0), Z),
    ],
)
def test_finite_cylinder_misses(ray: Ray) -> None:
    assert intersect(ray, CYLINDER) is None


def test_rotated_cylinder() -> None:
    axis = normalize((1, 1, 0))
    cylinder = Cylinder(ORIGIN, axis, 1, 4, WHITE)
    check_hit(Ray((0, 0, -5), Z), cylinder, 4, (0, 0, -1))
    check_hit(Ray((3, 3, 0), (-1, -1, 0)), cylinder, 3 * sqrt(2) - 2, axis)


def test_nearest_object_and_ties() -> None:
    orders: list[tuple[Shape, ...]] = [
        (SPHERE, PLANE, CYLINDER),
        (PLANE, CYLINDER, SPHERE),
    ]
    for objects in orders:
        hit = nearest_hit(FORWARD, objects)
        assert hit is not None and hit.shape is PLANE
    hit = nearest_hit(FORWARD, (CYLINDER, SPHERE))
    assert hit is not None and hit.shape is CYLINDER


def test_nested_objects_choose_nearest_exit() -> None:
    outer = Sphere(ORIGIN, 3, WHITE)
    inner = Sphere(ORIGIN, 1, WHITE)
    hit = nearest_hit(FORWARD, (outer, inner))
    assert hit is not None and hit.shape is inner and hit.t == 1


def test_max_distance_is_exclusive() -> None:
    assert nearest_hit(FORWARD, (SPHERE,), max_distance=4) is None
    assert nearest_hit(FORWARD, (SPHERE,), max_distance=4.01) is not None


def test_independent_origins_and_limits() -> None:
    origins = [[0, 0, 0], [0, 0, 1], [0, 0, 5], [0, 5, 5]]
    directions = [Z, Z, X, (0, -1, 0)]
    with np.errstate(all="raise"):
        hits = nearest_hits(origins, directions, (CYLINDER,), max_distance=[4, 4, 2, 5])
    np.testing.assert_array_equal(hits.object_index, [-1, 0, 0, 0])
    np.testing.assert_allclose(hits.t, [inf, 3, 1, 3])
    np.testing.assert_allclose(hits.point, [ORIGIN, (0, 0, 4), (1, 0, 5), (0, 2, 5)])
    np.testing.assert_allclose(hits.normal, [ORIGIN, (0, 0, -1), (-1, 0, 0), Y])


def test_empty_scene_and_empty_batch() -> None:
    assert nearest_hit(FORWARD, ()) is None
    hits = nearest_hits(ORIGIN, np.empty((0, 3)), (SPHERE, PLANE, CYLINDER))
    assert hits.t.shape == (0,)
    assert hits.normal.shape == (0, 3)


@pytest.mark.parametrize(
    "directions", [[ORIGIN], [(0, 2, 0)], [(0, 0, inf)], [1, 2, 3]]
)
def test_invalid_directions(directions: object) -> None:
    with pytest.raises(ValueError, match="направлен"):
        nearest_hits(ORIGIN, np.asarray(directions), (SPHERE,))


def test_parsed_scene_center_ray() -> None:
    scene = parse_scene_file(SCENES / "mixed.rt")
    camera = PerspectiveCamera(scene.camera, 101, 75)
    hit = nearest_hit(camera.ray_for_pixel(50, 37), scene.objects)
    assert hit is not None
    assert hit.shape is scene.objects[0]
    assert hit.t == 7
    assert hit.point == (0, 0, 2)


def test_reference_scene_visibility() -> None:
    scene = parse_scene_file(SCENES / "three.rt")
    camera = PerspectiveCamera(scene.camera, 160, 120)
    directions = camera.ray_directions().reshape(-1, 3)
    with np.errstate(all="raise"):
        hits = nearest_hits(scene.camera.position, directions, scene.objects)
    indices = hits.object_index.reshape(120, 160)
    assert set(np.unique(indices)) == {-1, 0, 1, 2, 3}
    assert (indices[0] == -1).all()
    assert (indices[-1] == 0).all()
    visible = hits.object_index >= 0
    np.testing.assert_allclose(np.linalg.norm(hits.normal[visible], axis=1), 1)
    assert ((directions * hits.normal).sum(axis=1) <= 1e-12).all()


@pytest.mark.parametrize(
    "shape",
    [Sphere((0, 0, 5), 1e-200, WHITE), Cylinder((0, 0, 5), Y, 1e-200, 2, WHITE)],
)
def test_radius_below_world_coordinate_precision(shape: Shape) -> None:
    with np.errstate(all="raise"):
        check_hit(FORWARD, shape, 5, (0, 0, -1))
        assert intersect(Ray((1e-180, 0, 0), Z), shape) is None


def test_large_sphere_exit_is_finite() -> None:
    with np.errstate(all="raise"):
        check_hit(FORWARD, Sphere(ORIGIN, 1e200, WHITE), 1e200, (0, 0, -1))


def test_camera_looking_down_sees_top_cap() -> None:
    scene = parse_scene_file(SCENES / "top.rt")
    camera = PerspectiveCamera(scene.camera, 5, 3)
    ray = camera.ray_for_pixel(2, 1)
    assert ray.direction == pytest.approx((0, -1, 0))
    hit = nearest_hit(ray, scene.objects)
    assert hit is not None and isinstance(hit.shape, Cylinder)
    assert hit.t == pytest.approx(8.8)
    assert hit.point == pytest.approx((0, 1.2, 0))
    assert hit.normal == pytest.approx((0, 1, 0))
