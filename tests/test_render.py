from pathlib import Path
from struct import unpack

import numpy as np
import pytest

from minirt.display import save_png
from minirt.parser import parse_scene_file
from minirt.render import render_flat

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def test_empty_scene_is_black() -> None:
    frame = render_flat(parse_scene_file(SCENES / "minimal.rt"), 40, 30)
    assert frame.shape == (30, 40, 3)
    assert frame.dtype == np.uint8
    assert not frame.any()


def test_sphere_on_black_background() -> None:
    frame = render_flat(parse_scene_file(SCENES / "sphere.rt"), 101, 75)
    np.testing.assert_array_equal(frame[37, 50], (255, 0, 0))
    np.testing.assert_array_equal(frame[0, 0], (0, 0, 0))
    np.testing.assert_array_equal(frame, frame[:, ::-1])
    np.testing.assert_array_equal(frame, frame[::-1])


def test_scene_palette_and_direction() -> None:
    scene = parse_scene_file(SCENES / "three.rt")
    frame = render_flat(scene, 160, 120)
    assert not frame[0].any()
    assert (frame[-1] == scene.objects[0].color).all()
    for obj in scene.objects:
        assert (frame == obj.color).all(axis=2).any()


def test_save_png_without_window(tmp_path: Path) -> None:
    frame = render_flat(parse_scene_file(SCENES / "three.rt"), 80, 60)
    path = tmp_path / "frame.png"
    save_png(frame, path)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert unpack(">II", data[16:24]) == (80, 60)


def test_save_png_rejects_other_formats(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="png"):
        save_png(np.zeros((2, 2, 3), dtype=np.uint8), tmp_path / "frame.jpg")
