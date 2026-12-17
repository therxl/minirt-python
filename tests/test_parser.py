from math import hypot
from pathlib import Path

import pytest

from minirt.errors import SceneError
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
        ("sp 0,0,0 0 0,0,0", "Diameter must be positive"),
        ("sp 0,0,0 -1 0,0,0", "Diameter must be positive"),
        ("sp 0,0,0 5e-324 0,0,0", "Diameter is too small"),
        ("cy 0,0,0 0,1,0 5e-324 2 0,0,0", "Diameter is too small"),
        ("cy 0,0,0 0,1,0 2 0 0,0,0", "Height must be positive"),
        ("pl 0,0,0 0,0,0 0,0,0", "Direction must not be zero"),
        ("pl 0,0,0 2,0,0 0,0,0", "Direction components"),
        ("sp nan,0,0 2 0,0,0", "Number must be finite"),
        ("sp 0,0,0 inf 0,0,0", "Number must be finite"),
        ("sp x,0,0 2 0,0,0", "Invalid number"),
        ("sp 0,0 2 0,0,0", "Expected three vector"),
        ("sp 0,0,0 2 256,0,0", "RGB components must be in"),
        ("sp 0,0,0 2 -1,0,0", "RGB components must be in"),
        ("sp 0,0,0 2 1.5,0,0", "RGB components must be integers"),
        ("sp 0,0,0 2 0,0", "Expected three RGB"),
        ("sp 0,0,0 2", "expects 3 fields"),
        ("unknown", "Unknown element"),
        ("A 0 0,0,0", "Duplicate ambient"),
        ("C 0,0,0 0,0,1 60", "Duplicate camera"),
        ("L 0,0,0 1.1 0,0,0", "Brightness must be in"),
        ("L 0,0,0 -0.1 0,0,0", "Brightness must be in"),
    ],
)
def test_invalid_element(line: str, message: str) -> None:
    with pytest.raises(SceneError) as error:
        parse_scene_text(BASE + line)
    assert message in error.value.message
    assert error.value.line == 4


@pytest.mark.parametrize("fov", ["0", "180", "-1", "181"])
def test_invalid_fov(fov: str) -> None:
    with pytest.raises(SceneError, match="FOV"):
        parse_scene_text(BASE.replace(" 60", " " + fov))


@pytest.mark.parametrize(
    "index,missing", [(0, "ambient"), (1, "camera"), (2, "light source")]
)
def test_required_elements(index: int, missing: str) -> None:
    lines = BASE.splitlines()
    del lines[index]
    with pytest.raises(SceneError, match="Missing " + missing) as error:
        parse_scene_text("\n".join(lines))
    assert error.value.line is None


def test_comments_and_boundaries() -> None:
    scene = parse_scene_text(
        "# comment\n\nA 0 0,255,0 # ambient\nC 0,0,0 0,0,1 179.9\nL 0,0,0 1 255,0,255\nL 1,0,0 0 0,0,0"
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
    "name,message",
    [
        ("missing_camera", "Missing camera"),
        ("invalid_color", "RGB"),
        ("zero_direction", "Direction must not be zero"),
        ("duplicate_camera", "Duplicate camera"),
    ],
)
def test_invalid_files(name: str, message: str) -> None:
    with pytest.raises(SceneError, match=message):
        parse_scene_file(SCENES / "bad" / (name + ".rt"))


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(SceneError, match="extension"):
        parse_scene_file(tmp_path / "scene.txt")
    with pytest.raises(SceneError, match="Cannot read"):
        parse_scene_file(tmp_path / "missing.rt")
    path = tmp_path / "invalid.rt"
    path.write_bytes(b"\xff")
    with pytest.raises(SceneError, match="Cannot read"):
        parse_scene_file(str(path))
