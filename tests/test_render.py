from pathlib import Path
from struct import unpack

import numpy as np
import pytest

from minirt.display import save_png
from minirt.parser import parse_scene_file, parse_scene_text
from minirt.render import render, render_flat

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


def test_sphere_casts_shadow_on_plane() -> None:
    scene = parse_scene_text(
        """A 0.2 255,255,255
C 0,2,-4 0,-0.5,1 60
L 0,4,0 0.8 255,255,255
pl 0,0,0 0,1,0 200,150,100
sp 0,2,0 1 255,0,0
"""
    )
    np.testing.assert_array_equal(render(scene, 1, 1)[0, 0], (40, 30, 20))
    np.testing.assert_array_equal(
        render(scene, 1, 1, shadows=False)[0, 0], (200, 150, 100)
    )


@pytest.mark.parametrize("name", ["sphere", "plane", "minimal"])
def test_no_self_shadow_on_isolated_surface(name: str) -> None:
    scene = parse_scene_file(SCENES / f"{name}.rt")
    lit = render(scene, 101, 75)
    np.testing.assert_array_equal(lit, render(scene, 101, 75, shadows=False))
    if name == "minimal":
        assert not lit.any()


@pytest.mark.parametrize("name", ["three", "cylinders"])
def test_lit_reference_frames(name: str) -> None:
    scene = parse_scene_file(SCENES / f"{name}.rt")
    with np.errstate(all="raise"):
        frame = render(scene, 160, 120)
        diffuse = render(scene, 160, 120, shadows=False)
    assert frame.shape == (120, 160, 3)
    assert frame.dtype == np.uint8
    assert not frame[0].any()
    assert frame[-1].any()
    assert (frame <= diffuse).all()
    assert (frame < diffuse).any()
    assert not np.array_equal(diffuse, render_flat(scene, 160, 120))
