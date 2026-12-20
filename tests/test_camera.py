from math import nan

import pytest

from minirt.camera import PerspectiveCamera
from minirt.math3d import dot, length
from minirt.scene import Camera, Vec3


def make_camera(
    direction: Vec3 = (0.0, 0.0, 1.0),
    fov: float = 90.0,
    width: int = 3,
    height: int = 3,
) -> PerspectiveCamera:
    camera = Camera(
        position=(0.0, 0.0, -5.0),
        direction=direction,
        fov=fov,
    )

    return PerspectiveCamera(camera, width, height)


def test_camera_basis() -> None:
    camera = make_camera()

    assert camera.forward == pytest.approx((0, 0, 1))
    assert camera.right == pytest.approx((1, 0, 0))
    assert camera.up == pytest.approx((0, 1, 0))


def test_center_pixel() -> None:
    camera = make_camera()
    ray = camera.ray_for_pixel(1, 1)

    assert ray.origin == (0, 0, -5)
    assert ray.direction == pytest.approx((0, 0, 1))


def test_single_pixel() -> None:
    camera = make_camera(width=1, height=1)

    assert camera.ray_for_pixel(0, 0).direction == pytest.approx(camera.forward)


def test_left_and_right_pixels() -> None:
    camera = make_camera()

    left = camera.ray_for_pixel(0, 1)
    right = camera.ray_for_pixel(2, 1)

    assert left.direction[0] < 0
    assert right.direction[0] > 0

    assert left.direction[0] == pytest.approx(-right.direction[0])


def test_top_and_bottom_pixels() -> None:
    camera = make_camera()

    top = camera.ray_for_pixel(1, 0)
    bottom = camera.ray_for_pixel(1, 2)

    assert top.direction[1] > 0
    assert bottom.direction[1] < 0

    assert top.direction[1] == pytest.approx(-bottom.direction[1])


def test_aspect_ratio() -> None:
    camera = make_camera(width=1600, height=800)

    assert camera.half_width == pytest.approx(1.0)
    assert camera.half_height == pytest.approx(0.5)


def test_horizontal_fov() -> None:
    camera = make_camera(fov=60)

    assert camera.half_width == pytest.approx(0.5773502691896257)


def test_fov_changes_ray_direction() -> None:
    narrow = make_camera(fov=30)
    wide = make_camera(fov=120)

    narrow_ray = narrow.ray_for_pixel(2, 1)
    wide_ray = wide.ray_for_pixel(2, 1)

    assert wide_ray.direction[0] > narrow_ray.direction[0]


@pytest.mark.parametrize(
    "direction",
    [
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, -1.0),
    ],
)
def test_rotated_camera(direction: Vec3) -> None:
    camera = make_camera(direction=direction)

    assert length(camera.forward) == pytest.approx(1.0)
    assert length(camera.right) == pytest.approx(1.0)
    assert length(camera.up) == pytest.approx(1.0)

    assert dot(camera.forward, camera.right) == pytest.approx(0)
    assert dot(camera.forward, camera.up) == pytest.approx(0)
    assert dot(camera.right, camera.up) == pytest.approx(0)

    ray = camera.ray_for_pixel(1, 1)

    assert ray.direction == pytest.approx(camera.forward)


@pytest.mark.parametrize(
    ("x", "y"),
    [(0, 0), (0, 2), (2, 0), (2, 2), (1, 1)],
)
def test_ray_normalization(x: int, y: int) -> None:
    camera = make_camera()
    ray = camera.ray_for_pixel(x, y)

    assert length(ray.direction) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 3), (3, 0), (-1, 3), (3, -1)],
)
def test_invalid_dimensions(width: int, height: int) -> None:
    with pytest.raises(ValueError):
        make_camera(width=width, height=height)


@pytest.mark.parametrize("fov", [0.0, -1.0, 180.0, 181.0, nan])
def test_invalid_fov(fov: float) -> None:
    with pytest.raises(ValueError):
        make_camera(fov=fov)


@pytest.mark.parametrize(
    ("x", "y"),
    [(-1, 0), (0, -1), (3, 0), (0, 3)],
)
def test_invalid_pixel(x: int, y: int) -> None:
    camera = make_camera()

    with pytest.raises(ValueError):
        camera.ray_for_pixel(x, y)


def test_invalid_direction() -> None:
    with pytest.raises(ValueError):
        make_camera(direction=(0, 0, 0))


def test_invalid_position() -> None:
    camera = Camera(
        position=(nan, 0, 0),
        direction=(0, 0, 1),
        fov=90,
    )

    with pytest.raises(ValueError):
        PerspectiveCamera(camera, 3, 3)


@pytest.mark.parametrize("direction", [(0, 0, 1), (0, -1, 0), (1, 2, 3)])
@pytest.mark.parametrize("size", [(1, 1), (4, 3), (3, 6)])
def test_ray_grid_matches_scalar_rays(direction: Vec3, size: tuple[int, int]) -> None:
    width, height = size
    camera = make_camera(direction, width=width, height=height)
    grid = camera.ray_directions()
    assert grid.shape == (height, width, 3)
    for y in range(height):
        for x in range(width):
            assert grid[y, x] == pytest.approx(camera.ray_for_pixel(x, y).direction)


@pytest.mark.parametrize("vertical", [-1.0, 1.0])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_near_vertical_camera_keeps_orientation(vertical: float, sign: float) -> None:
    for z in (0.045, 0.044, 1e-12):
        camera = make_camera((0.0, vertical, sign * z))
        assert camera.right == pytest.approx((sign, 0.0, 0.0))
        assert camera.ray_for_pixel(2, 1).direction[0] * sign > 0
        assert camera.ray_directions()[1, 2, 0] * sign > 0


def test_corner_rays_use_horizontal_fov() -> None:
    # При угле 90° и размере 5×3 центр углового пикселя смещён
    # от оптической оси на 4/5 по горизонтали и 2/5 по вертикали.
    camera = make_camera(width=5, height=3, fov=90)
    for x, y, dx, dy in [(0, 0, -4, 2), (4, 2, 4, -2)]:
        right, up, forward = camera.ray_for_pixel(x, y).direction
        assert right / forward == pytest.approx(dx / 5)
        assert up / forward == pytest.approx(dy / 5)
