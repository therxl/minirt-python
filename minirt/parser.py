from math import hypot, isfinite
from pathlib import Path

from minirt.errors import SceneError
from minirt.scene import (
    Ambient,
    Camera,
    Color,
    Cylinder,
    Light,
    Plane,
    Scene,
    Shape,
    Sphere,
    Vec3,
)


def _number(value: str, line: int) -> float:
    try:
        result = float(value)
    except ValueError:
        raise SceneError(f"Invalid number: {value}", line) from None

    if not isfinite(result):
        raise SceneError("Number must be finite", line)

    return result


def _vector(value: str, line: int) -> Vec3:
    parts = value.split(",")

    if len(parts) != 3:
        raise SceneError("Expected three vector components", line)

    return (
        _number(parts[0], line),
        _number(parts[1], line),
        _number(parts[2], line),
    )


def _direction(value: str, line: int) -> Vec3:
    x, y, z = _vector(value, line)

    if any(not -1.0 <= component <= 1.0 for component in (x, y, z)):
        raise SceneError("Direction components must be in [-1, 1]", line)

    scale = max(abs(x), abs(y), abs(z))

    if scale == 0:
        raise SceneError("Direction must not be zero", line)

    x, y, z = x / scale, y / scale, z / scale
    length = hypot(x, y, z)

    return x / length, y / length, z / length


def _color(value: str, line: int) -> Color:
    parts = value.split(",")

    if len(parts) != 3:
        raise SceneError("Expected three RGB components", line)

    try:
        r, g, b = (int(part) for part in parts)
    except ValueError:
        raise SceneError("RGB components must be integers", line) from None

    if any(not 0 <= component <= 255 for component in (r, g, b)):
        raise SceneError("RGB components must be in [0, 255]", line)

    return r, g, b


def _ratio(value: str, line: int) -> float:
    result = _number(value, line)

    if not 0.0 <= result <= 1.0:
        raise SceneError("Brightness must be in [0, 1]", line)

    return result


def _positive(value: str, name: str, line: int) -> float:
    result = _number(value, line)

    if result <= 0:
        raise SceneError(f"{name} must be positive", line)

    return result


def _radius(value: str, line: int) -> float:
    radius = _positive(value, "Diameter", line) / 2
    if radius == 0:
        raise SceneError("Diameter is too small to represent a positive radius", line)
    return radius


def _fov(value: str, line: int) -> float:
    result = _number(value, line)

    if not 0 < result < 180:
        raise SceneError("FOV must be between 0 and 180", line)

    return result


def _check_fields(
    fields: list[str],
    expected: int,
    line: int,
) -> None:
    if len(fields) != expected:
        raise SceneError(
            f"{fields[0]} expects {expected - 1} fields",
            line,
        )


def parse_scene_text(text: str) -> Scene:
    ambient: Ambient | None = None
    camera: Camera | None = None
    lights: list[Light] = []
    objects: list[Shape] = []

    for line, raw in enumerate(text.splitlines(), start=1):
        content = raw.split("#", 1)[0].strip()

        if not content:
            continue

        fields = content.split()
        kind = fields[0]

        match kind:
            case "A":
                _check_fields(fields, 3, line)

                if ambient is not None:
                    raise SceneError("Duplicate ambient light", line)

                ambient = Ambient(
                    ratio=_ratio(fields[1], line),
                    color=_color(fields[2], line),
                )

            case "C":
                _check_fields(fields, 4, line)

                if camera is not None:
                    raise SceneError("Duplicate camera", line)

                camera = Camera(
                    position=_vector(fields[1], line),
                    direction=_direction(fields[2], line),
                    fov=_fov(fields[3], line),
                )

            case "L":
                _check_fields(fields, 4, line)

                lights.append(
                    Light(
                        position=_vector(fields[1], line),
                        ratio=_ratio(fields[2], line),
                        color=_color(fields[3], line),
                    )
                )

            case "sp":
                _check_fields(fields, 4, line)

                objects.append(
                    Sphere(
                        center=_vector(fields[1], line),
                        radius=_radius(fields[2], line),
                        color=_color(fields[3], line),
                    )
                )

            case "pl":
                _check_fields(fields, 4, line)

                objects.append(
                    Plane(
                        point=_vector(fields[1], line),
                        normal=_direction(fields[2], line),
                        color=_color(fields[3], line),
                    )
                )

            case "cy":
                _check_fields(fields, 6, line)

                objects.append(
                    Cylinder(
                        center=_vector(fields[1], line),
                        axis=_direction(fields[2], line),
                        radius=_radius(fields[3], line),
                        height=_positive(fields[4], "Height", line),
                        color=_color(fields[5], line),
                    )
                )

            case _:
                raise SceneError(f"Unknown element: {kind}", line)

    if ambient is None:
        raise SceneError("Missing ambient light (A)")

    if camera is None:
        raise SceneError("Missing camera (C)")

    if not lights:
        raise SceneError("Missing light source (L)")

    return Scene(
        ambient=ambient,
        camera=camera,
        lights=tuple(lights),
        objects=tuple(objects),
    )


def parse_scene_file(path: str | Path) -> Scene:
    file = Path(path)

    if file.suffix != ".rt":
        raise SceneError("Scene file must have .rt extension")

    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise SceneError(f"Cannot read scene file: {error}") from None

    return parse_scene_text(text)
