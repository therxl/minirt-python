"""Перспективная камера и построение первичных лучей."""

from dataclasses import dataclass, field
from math import isfinite, radians, tan

import numpy as np
from numpy.typing import NDArray

from minirt.math3d import add, cross, normalize, scale
from minirt.ray import Ray
from minirt.scene import Camera, Vec3


@dataclass(frozen=True)
class PerspectiveCamera:
    camera: Camera
    width: int
    height: int

    forward: Vec3 = field(init=False)
    right: Vec3 = field(init=False)
    up: Vec3 = field(init=False)

    half_width: float = field(init=False)
    half_height: float = field(init=False)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Ширина и высота изображения должны быть положительными")

        if not isfinite(self.camera.fov) or not 0 < self.camera.fov < 180:
            raise ValueError("Угол обзора должен быть больше 0 и меньше 180 градусов")

        if not all(isfinite(x) for x in self.camera.position):
            raise ValueError("Координаты камеры должны быть конечными числами")

        forward = normalize(self.camera.direction)

        world_up: Vec3 = (0.0, 1.0, 0.0)

        if forward[0] == 0.0 and forward[2] == 0.0:
            world_up = (0.0, 0.0, 1.0)

        right = normalize(cross(world_up, forward))
        up = normalize(cross(forward, right))

        aspect_ratio = self.width / self.height

        half_width = tan(radians(self.camera.fov) / 2.0)
        half_height = half_width / aspect_ratio

        object.__setattr__(self, "forward", forward)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "up", up)

        object.__setattr__(self, "half_width", half_width)
        object.__setattr__(self, "half_height", half_height)

    def ray_for_pixel(self, x: int, y: int) -> Ray:
        """Провести луч из камеры через центр пикселя."""
        if not 0 <= x < self.width or not 0 <= y < self.height:
            raise ValueError("Координаты пикселя выходят за границы изображения")

        screen_x = (2.0 * (x + 0.5) / self.width - 1.0) * self.half_width

        screen_y = (1.0 - 2.0 * (y + 0.5) / self.height) * self.half_height

        direction = add(
            self.forward,
            add(
                scale(self.right, screen_x),
                scale(self.up, screen_y),
            ),
        )

        return Ray(self.camera.position, direction)

    def ray_directions(
        self, start_row: int = 0, end_row: int | None = None
    ) -> NDArray[np.float64]:
        """Построить лучи для строк от start_row до end_row, исключая последнюю границу."""
        if end_row is None:
            end_row = self.height
        if not 0 <= start_row <= end_row <= self.height:
            raise ValueError("Неверный диапазон строк изображения")
        x = (2 * (np.arange(self.width) + 0.5) / self.width - 1) * self.half_width
        y = (
            1 - 2 * (np.arange(start_row, end_row) + 0.5) / self.height
        ) * self.half_height
        directions = (
            np.asarray(self.forward)
            + x[None, :, None] * self.right
            + y[:, None, None] * self.up
        )
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        return directions
