"""Модель сцены, источников света и геометрических объектов."""

from dataclasses import dataclass

Vec3 = tuple[float, float, float]
Color = tuple[int, int, int]


@dataclass(frozen=True)
class Ambient:
    ratio: float
    color: Color


@dataclass(frozen=True)
class Camera:
    position: Vec3
    direction: Vec3
    fov: float


@dataclass(frozen=True)
class Light:
    position: Vec3
    ratio: float
    color: Color


@dataclass(frozen=True)
class Sphere:
    center: Vec3
    radius: float
    color: Color


@dataclass(frozen=True)
class Plane:
    point: Vec3
    normal: Vec3
    color: Color


@dataclass(frozen=True)
class Cylinder:
    center: Vec3
    axis: Vec3
    radius: float
    height: float
    color: Color


Shape = Sphere | Plane | Cylinder


@dataclass(frozen=True)
class Scene:
    ambient: Ambient
    camera: Camera
    lights: tuple[Light, ...]
    objects: tuple[Shape, ...]
