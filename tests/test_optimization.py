"""Regression cases for batched rendering, bounding spheres and shadow rays."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import benchmark
from minirt import render as renderer
from minirt.camera import PerspectiveCamera
from minirt.intersections import nearest_hits, occluded
from minirt.parser import parse_scene_file
from minirt.scene import Camera, Cylinder, Sphere, Vec3

SCENES = Path(__file__).resolve().parents[1] / "scenes"
WHITE = (255, 255, 255)


@pytest.mark.parametrize("view", [(0, 0, 1), (0, 1, 0), (0, -1, 1e-8), (-1, 2, 3)])
def test_bands_keep_the_same_camera(view: Vec3) -> None:
    camera = PerspectiveCamera(Camera((2, 1, 0), view, 61), 81, 49)
    rows = [
        camera.ray_directions(0, 1),
        camera.ray_directions(1, 32),
        camera.ray_directions(32, 49),
    ]
    grid = camera.ray_directions()
    np.testing.assert_array_equal(np.concatenate(rows), grid)
    np.testing.assert_allclose(grid[24, 40], camera.forward)
    assert camera.ray_directions(12, 12).shape == (0, 81, 3)


@pytest.mark.parametrize("start,stop", [(-1, 1), (0, 5), (2, 1)])
def test_reject_invalid_band(start: int, stop: int) -> None:
    camera = PerspectiveCamera(Camera((0, 0, 0), (0, 0, 1), 60), 3, 4)
    with pytest.raises(ValueError, match="row"):
        camera.ray_directions(start, stop)


@pytest.mark.parametrize("name", ["three", "cylinders", "minimal", "mixed"])
@pytest.mark.parametrize("mode", ["flat", "diffuse", "lit"])
def test_chunk_size_cannot_change_pixels(
    monkeypatch: pytest.MonkeyPatch, name: str, mode: str
) -> None:
    scene = parse_scene_file(SCENES / f"{name}.rt")

    def pixels() -> bytes:
        if mode == "flat":
            return renderer.render_flat(scene, 109, 71).tobytes()
        return renderer.render(scene, 109, 71, shadows=mode == "lit").tobytes()

    monkeypatch.setattr(renderer, "_BATCH_PIXELS", 109 * 71)
    expected = pixels()
    for budget in (1, 109 * 9 + 1):
        monkeypatch.setattr(renderer, "_BATCH_PIXELS", budget)
        assert pixels() == expected


def test_culling_preserves_tangents_caps_and_interior_exits() -> None:
    # Each small group is also traced by the direct path without culling.
    origins = np.array(
        [[1.0, 0.0, 0.0], [1.0, 5.0, 4.0], [0.0, 0.0, 4.0], [7.0, 1.0, 0.0]]
    )
    directions = np.array(
        [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    for shape in (
        Sphere((0, 0, 4), 1, WHITE),
        Cylinder((0, 0, 4), (0, 1, 0), 1, 4, WHITE),
    ):
        expected = nearest_hits(origins, directions, (shape,))
        hits = nearest_hits(
            np.tile(origins, (32, 1)), np.tile(directions, (32, 1)), (shape,)
        )
        np.testing.assert_array_equal(hits.t, np.tile(expected.t, 32))
        np.testing.assert_array_equal(hits.normal, np.tile(expected.normal, (32, 1)))


@pytest.mark.parametrize("name", ["minimal", "three", "cylinders"])
def test_occlusion_matches_direct_visibility(name: str) -> None:
    scene = parse_scene_file(SCENES / f"{name}.rt")
    rng = np.random.default_rng(42)
    origins = rng.uniform(-5, 6, (513, 3))
    directions = rng.normal(size=(len(origins), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    limits = rng.uniform(0, 20, len(origins))
    # Keep reference groups smaller than the broad-phase threshold.
    expected = []
    for start in range(0, len(origins), 31):
        part = slice(start, start + 31)
        direct = nearest_hits(
            origins[part], directions[part], scene.objects, max_distance=limits[part]
        )
        expected.append(direct.object_index >= 0)
    result = occluded(origins, directions, scene.objects, max_distance=limits)
    np.testing.assert_array_equal(result, np.concatenate(expected))


def test_shadow_segment_excludes_endpoint() -> None:
    shape = Sphere((0, 0, 5), 1, WHITE)
    rays = np.tile([0.0, 0.0, 1.0], (128, 1))
    limits = np.tile([0.0, 3.0, 4.0, 4.1], 32)
    result = occluded((0, 0, 0), rays, (shape,), max_distance=limits)
    np.testing.assert_array_equal(result, limits > 4)


def test_overflow_in_bounding_sphere_keeps_real_hits() -> None:
    shape = Sphere((0, 0, 0), 1e200, WHITE)
    rays = np.tile([0.0, 0.0, 1.0], (128, 1))
    with np.errstate(all="raise"):
        hits = nearest_hits((0, 0, 0), rays, (shape,))
    np.testing.assert_allclose(hits.t, 1e200, rtol=1e-14)


def test_benchmark_checks_rendered_pixels() -> None:
    path = SCENES / "three.rt"
    samples, digest = benchmark.measure(path, 40, 30, 2)
    assert len(samples) == 2 and min(samples) >= 0
    assert digest == sha256(renderer.render(parse_scene_file(path), 40, 30)).hexdigest()


def test_benchmark_rejects_empty_series() -> None:
    with pytest.raises(ValueError, match="positive"):
        benchmark.measure(SCENES / "three.rt", 40, 30, 0)
