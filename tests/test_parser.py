from math import hypot
from pathlib import Path

import pytest

from minirt.errors import SceneError, SceneFormatError
from minirt.parser import parse_scene_file, parse_scene_text
from minirt.scene import Ambient, Camera, Cylinder, Light, Plane, Sphere

BASE = "A 0.2 255,255,255\nC 0,0,-5 0,0,1 60\nL 0,5,-3 0.8 255,255,255\n"
SCENES = Path(__file__).resolve().parents[1] / "scenes"


def test_full_scene() -> None:
    scene = parse_scene_text(
        BASE + "sp 0,0,3 2 255,0,0\npl 0,-1,0 0,1,0 0,255,0\ncy 2,0,3 0,1,0 2 4 0,0,255"
    )
    assert scene.ambient == Ambient(0.2, (255, 255, 255))
    assert scene.camera == Camera((0, 0, -5), (0, 0, 1), 60)
    assert scene.lights == (Light((0, 5, -3), 0.8, (255, 255, 255)),)
    assert scene.objects == (
        Sphere((0, 0, 3), 1, (255, 0, 0)),
        Plane((0, -1, 0), (0, 1, 0), (0, 255, 0)),
        Cylinder((2, 0, 3), (0, 1, 0), 1, 4, (0, 0, 255)),
    )


@pytest.mark.parametrize("direction", ["1,1,1", "5e-324,5e-324,0", "-1,0,0"])
def test_normalization(direction: str) -> None:
    scene = parse_scene_text(BASE.replace("0,0,1 60", direction + " 60"))
    assert hypot(*scene.camera.direction) == pytest.approx(1)


@pytest.mark.parametrize(
    "line,message",
    [
        ("sp 0,0,0 0 0,0,0", "«диаметр» должен быть больше нуля"),
        ("sp 0,0,0 -1 0,0,0", "«диаметр» должен быть больше нуля"),
        ("sp 0,0,0 5e-324 0,0,0", "«диаметр» слишком мало"),
        ("cy 0,0,0 0,1,0 5e-324 2 0,0,0", "«диаметр» слишком мало"),
        ("cy 0,0,0 0,1,0 2 0 0,0,0", "«высота» должен быть больше нуля"),
        ("cy 0,0,0 0,1,0 2 5e-324 0,0,0", "«высота» слишком мало"),
        ("pl 0,0,0 0,0,0 0,0,0", "Направление нельзя задавать нулевым вектором"),
        ("pl 0,0,0 2,0,0 0,0,0", "Компоненты направления"),
        ("sp nan,0,0 2 0,0,0", "Число должно быть конечным"),
        ("sp 0,0,0 inf 0,0,0", "Число должно быть конечным"),
        ("sp x,0,0 2 0,0,0", "Некорректное число"),
        ("sp 0,0 2 0,0,0", "Укажите три компоненты"),
        ("sp 0,0,0 2 256,0,0", "Значения RGB должны быть в диапазоне"),
        ("sp 0,0,0 2 -1,0,0", "Значения RGB должны быть в диапазоне"),
        ("sp 0,0,0 2 1.5,0,0", "Значения RGB должны быть целыми числами"),
        ("sp 0,0,0 2 0,0", "Укажите три канала RGB"),
        ("sp 0,0,0 2", "Ожидалось 3"),
        ("unknown", "Неизвестный элемент"),
        ("A 0 0,0,0", "Фоновый свет задан повторно"),
        ("C 0,0,0 0,0,1 60", "Камера задана повторно"),
        ("L 0,0,0 1.1 0,0,0", "Яркость источника света должна быть в диапазоне"),
        ("L 0,0,0 -0.1 0,0,0", "Яркость источника света должна быть в диапазоне"),
    ],
)
def test_invalid_element(line: str, message: str) -> None:
    with pytest.raises(SceneError) as error:
        parse_scene_text(BASE + line)
    assert message in error.value.message
    assert error.value.line == 4


@pytest.mark.parametrize("fov", ["0", "180", "-1", "181", "5e-324"])
def test_invalid_fov(fov: str) -> None:
    with pytest.raises(SceneError, match="Угол обзора"):
        parse_scene_text(BASE.replace(" 60", " " + fov))


@pytest.mark.parametrize(
    "index,missing",
    [
        (0, "Не задан фоновый свет"),
        (1, "Не задана камера"),
        (2, "Не задан источник света"),
    ],
)
def test_required_elements(index: int, missing: str) -> None:
    lines = BASE.splitlines()
    del lines[index]
    with pytest.raises(SceneError, match=missing) as error:
        parse_scene_text("\n".join(lines))
    assert error.value.line is None


def test_comments_and_boundaries() -> None:
    scene = parse_scene_text(
        "# комментарий\n\nA 0 0,255,0 # фоновый свет\nC 0,0,0 0,0,1 179.9\nL 0,0,0 1 255,0,255\nL 1,0,0 0 0,0,0"
    )
    assert len(scene.lights) == 2
    assert scene.objects == ()
    assert scene.ambient.ratio == 0
    assert scene.lights[0].ratio == 1


@pytest.mark.parametrize(
    "name,count",
    [("minimal", 0), ("sphere", 1), ("plane", 1), ("cylinder", 1), ("mixed", 3)],
)
def test_valid_files(name: str, count: int) -> None:
    assert len(parse_scene_file(SCENES / (name + ".rt")).objects) == count


@pytest.mark.parametrize(
    "name,line,message",
    [
        ("missing_camera", None, "Не задана камера"),
        ("missing_ambient", None, "Не задан фоновый свет"),
        ("missing_light", None, "Не задан источник света"),
        ("invalid_color", 4, "Значения RGB должны быть в диапазоне"),
        ("fractional_color", 4, "Значения RGB должны быть целыми числами"),
        ("zero_direction", 2, "Направление нельзя задавать нулевым вектором"),
        ("duplicate_camera", 4, "Камера задана повторно"),
        ("missing_fields", 6, "Ожидалось 3, получено 2"),
    ],
)
def test_invalid_files(name: str, line: int | None, message: str) -> None:
    with pytest.raises(SceneFormatError) as error:
        parse_scene_file(SCENES / "bad" / f"{name}.rt")
    assert message in error.value.message
    assert error.value.line == line


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(SceneError, match="расширение"):
        parse_scene_file(tmp_path / "scene.txt")
    with pytest.raises(FileNotFoundError):
        parse_scene_file(tmp_path / "missing.rt")
    path = tmp_path / "invalid.rt"
    path.write_bytes(b"\xff")
    with pytest.raises(SceneError, match="Не удалось прочитать"):
        parse_scene_file(str(path))


def test_reference_scene_fields() -> None:
    scene = parse_scene_file(SCENES / "three.rt")
    assert scene.ambient == Ambient(0.2, (255, 255, 255))
    assert scene.camera.position == (0, 3, -10)
    norm = hypot(0.2, 1)
    assert scene.camera.direction == pytest.approx((0, -0.2 / norm, 1 / norm))
    assert scene.camera.fov == 70
    assert scene.lights == (Light((-6, 8, -4), 0.8, (255, 255, 255)),)
    assert scene.objects == (
        Plane((0, -1, 0), (0, 1, 0), (200, 200, 200)),
        Sphere((-2.5, 0.2, 4), 1.5, (220, 50, 50)),
        Sphere((2.5, -0.2, 2.5), 0.8, (60, 200, 80)),
        Cylinder((5, 0, 7), (0, 1, 0), 1, 4, (70, 110, 230)),
    )


def test_windows_scene_encoding(tmp_path: Path) -> None:
    path = tmp_path / "сцена.rt"
    path.write_text(BASE, encoding="utf-8-sig", newline="\r\n")
    assert parse_scene_file(path) == parse_scene_text(BASE)
    path.write_text("# описание\n\n" + BASE + "sp ошибка", encoding="utf-8-sig")
    with pytest.raises(SceneError, match="Строка 6 — Для элемента sp"):
        parse_scene_file(path)


def test_bom_is_only_allowed_at_the_beginning() -> None:
    with pytest.raises(SceneError, match="Строка 4 — Неизвестный элемент"):
        parse_scene_text(BASE + "\ufeffsp 0,0,3 2 255,0,0")


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_encoding_error_line(tmp_path: Path, newline: bytes) -> None:
    path = tmp_path / "сцена.rt"
    prefix = "# пример".encode("utf-8-sig") + newline * 2 + b"sp "
    path.write_bytes(prefix + b"\xff")
    with pytest.raises(SceneError) as error:
        parse_scene_file(path)
    assert error.value.line == 3
    assert f"байте {len(prefix) + 1}" in error.value.message


@pytest.mark.parametrize(
    "index,source",
    [(0, "фонового света"), (2, "источника света")],
)
def test_brightness_error_points_to_source(index: int, source: str) -> None:
    lines = BASE.splitlines()
    lines[index] = lines[index].replace("0.2 ", "1.5 ").replace("0.8 ", "1.5 ")
    with pytest.raises(SceneError) as error:
        parse_scene_text("\n".join(lines))
    assert error.value.line == index + 1
    assert source in error.value.message
    assert "1.5" in error.value.message


def test_normalized_plane_and_cylinder() -> None:
    scene = parse_scene_text(
        BASE + "pl 0,0,0 0,0.3,0.4 1,2,3\ncy 0,1,0 -0.3,0,0.4 2 2 3,2,1"
    )
    plane, cylinder = scene.objects
    assert isinstance(plane, Plane) and isinstance(cylinder, Cylinder)
    assert plane.normal == pytest.approx((0, 0.6, 0.8))
    assert cylinder.axis == pytest.approx((-0.6, 0, 0.8))
