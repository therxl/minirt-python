"""Чтение и проверка элементов сцены в формате .rt."""

from math import hypot, isfinite, radians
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
        raise SceneError(f"Некорректное число «{value}»", line) from None

    if not isfinite(result):
        raise SceneError("Число должно быть конечным", line)

    return result


def _vector(value: str, line: int) -> Vec3:
    parts = value.split(",")

    if len(parts) != 3:
        raise SceneError("Укажите три компоненты вектора", line)

    return (
        _number(parts[0], line),
        _number(parts[1], line),
        _number(parts[2], line),
    )


def _direction(value: str, line: int) -> Vec3:
    x, y, z = _vector(value, line)

    if any(not -1.0 <= component <= 1.0 for component in (x, y, z)):
        raise SceneError(
            "Компоненты направления должны лежать в диапазоне от −1 до 1", line
        )

    scale = max(abs(x), abs(y), abs(z))

    if scale == 0:
        raise SceneError("Направление нельзя задавать нулевым вектором", line)

    x, y, z = x / scale, y / scale, z / scale
    length = hypot(x, y, z)

    return x / length, y / length, z / length


def _color(value: str, line: int) -> Color:
    parts = value.split(",")

    if len(parts) != 3:
        raise SceneError("Укажите три канала RGB", line)

    try:
        r, g, b = (int(part) for part in parts)
    except ValueError:
        raise SceneError("Значения RGB должны быть целыми числами", line) from None

    if any(not 0 <= component <= 255 for component in (r, g, b)):
        raise SceneError("Значения RGB должны быть в диапазоне [0, 255]", line)

    return r, g, b


def _ratio(value: str, line: int, source: str) -> float:
    result = _number(value, line)

    if not 0.0 <= result <= 1.0:
        raise SceneError(
            f"Яркость {source} должна быть в диапазоне [0, 1]. Получено {value}", line
        )

    return result


def _positive(value: str, name: str, line: int) -> float:
    result = _number(value, line)

    if result <= 0:
        raise SceneError(f"Параметр «{name}» должен быть больше нуля", line)
    if result / 2 == 0:
        raise SceneError(
            f"Значение параметра «{name}» слишком мало для деления пополам", line
        )

    return result


def _radius(value: str, line: int) -> float:
    return _positive(value, "диаметр", line) / 2


def _fov(value: str, line: int) -> float:
    result = _number(value, line)

    if not 0 < result < 180:
        raise SceneError("Угол обзора должен быть больше 0 и меньше 180 градусов", line)
    if radians(result) / 2 == 0:
        raise SceneError("Угол обзора слишком мал для построения проекции", line)

    return result


def _check_fields(
    fields: list[str],
    expected: int,
    line: int,
) -> None:
    if len(fields) != expected:
        raise SceneError(
            f"Для элемента {fields[0]} неверно указано число полей. Ожидалось {expected - 1}, получено {len(fields) - 1}",
            line,
        )


def parse_scene_text(text: str) -> Scene:
    ambient: Ambient | None = None
    camera: Camera | None = None
    lights: list[Light] = []
    objects: list[Shape] = []

    # Некоторые редакторы Windows добавляют метку UTF-8 в начало файла.
    for line, raw in enumerate(text.removeprefix("\ufeff").splitlines(), start=1):
        content = raw.split("#", 1)[0].strip()

        if not content:
            continue

        fields = content.split()
        kind = fields[0]

        match kind:
            case "A":
                _check_fields(fields, 3, line)

                if ambient is not None:
                    raise SceneError("Фоновый свет задан повторно", line)

                ambient = Ambient(
                    ratio=_ratio(fields[1], line, "фонового света"),
                    color=_color(fields[2], line),
                )

            case "C":
                _check_fields(fields, 4, line)

                if camera is not None:
                    raise SceneError("Камера задана повторно", line)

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
                        ratio=_ratio(fields[2], line, "источника света"),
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
                        height=_positive(fields[4], "высота", line),
                        color=_color(fields[5], line),
                    )
                )

            case _:
                raise SceneError(f"Неизвестный элемент «{kind}»", line)

    if ambient is None:
        raise SceneError("Не задан фоновый свет (A)")

    if camera is None:
        raise SceneError("Не задана камера (C)")

    if not lights:
        raise SceneError("Не задан источник света (L)")

    return Scene(
        ambient=ambient,
        camera=camera,
        lights=tuple(lights),
        objects=tuple(objects),
    )


def parse_scene_file(path: str | Path) -> Scene:
    file = Path(path)

    if file.suffix != ".rt":
        raise SceneError("Файл сцены должен иметь расширение .rt")

    data = file.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        # CRLF считается одним переводом строки, как при разборе текста.
        prefix = data[: error.start].decode("utf-8")
        line = len((prefix + "?").splitlines())
        raise SceneError(
            f"Не удалось прочитать сцену в кодировке UTF-8. Ошибка в байте {error.start + 1}",
            line,
        ) from None

    return parse_scene_text(text)
