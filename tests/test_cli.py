import os
import re
import subprocess
import sys
from pathlib import Path
from struct import unpack

import numpy as np
import pytest
from numpy.typing import NDArray

import main as cli
from minirt import display
from minirt.errors import RtError, SceneFormatError
from minirt.parser import parse_scene_file

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scenes"
THREE = str(SCENES / "three.rt")


def run_cli(*args: str, no_site: bool = False) -> subprocess.CompletedProcess[str]:
    python = [sys.executable, "-S", "-E", "-X", "utf8"] if no_site else [sys.executable]
    return subprocess.run(
        [*python, str(ROOT / "main.py"), *args],
        cwd=ROOT,
        env={**os.environ, "SDL_VIDEODRIVER": "nonexistent", "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


def test_default_image_size() -> None:
    args = cli.arguments([THREE])
    assert (args.width, args.height) == (800, 600)
    assert args.out is None
    assert not args.no_window


def test_help() -> None:
    result = run_cli("--help", no_site=True)
    assert result.returncode == 0
    assert not result.stderr
    assert "Запуск" in result.stdout
    assert "Параметры" in result.stdout
    assert "usage:" not in result.stdout.lower()
    text = " ".join(result.stdout.split())
    assert "python main.py scenes/three.rt --out image.png --no-window" in text
    for option in ("--width", "--height", "--out", "--no-window"):
        assert option in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        [],
        [THREE, "--width", "0"],
        [THREE, "--height", "-7"],
        [THREE, "--height", "3.2"],
        [THREE, "--width", "4294967296"],
        [THREE, "--height"],
        [THREE, "--out", "frame.jpg"],
        [THREE, "--out"],
        [THREE, "--unknown"],
        [THREE, "--no-w"],
        [THREE, THREE],
    ],
)
def test_invalid_arguments(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2
    output = capsys.readouterr()
    assert "Запуск" in output.err
    assert not output.out


@pytest.mark.parametrize(
    "name,detail",
    [
        ("duplicate_camera", "Строка 4 — Камера задана повторно"),
        ("invalid_color", "Строка 4 — Значения RGB"),
        ("missing_camera", "Не задана камера"),
        ("zero_direction", "Строка 2 — Направление"),
    ],
)
def test_bad_files(name: str, detail: str, capsys: pytest.CaptureFixture[str]) -> None:
    path = SCENES / "bad" / f"{name}.rt"
    with pytest.raises(SceneFormatError) as error:
        parse_scene_file(path)
    assert isinstance(error.value, RtError)
    assert cli.main([str(path), "--no-window"]) == 1
    output = capsys.readouterr()
    assert output.err.startswith("Error\n" + detail)
    assert "Traceback" not in output.err
    assert not output.out


def test_missing_file(tmp_path: Path) -> None:
    result = run_cli(str(tmp_path / "missing.rt"), "--no-window")
    assert result.returncode == 1
    assert result.stderr.startswith("Error\n")
    assert "missing.rt" in result.stderr and "Traceback" not in result.stderr
    assert not result.stdout


def test_invalid_scene_does_not_replace_image(tmp_path: Path) -> None:
    out = tmp_path / "old.png"
    out.write_bytes(b"original")
    assert cli.main(["bad.txt", "--out", str(out), "--no-window"]) == 1
    assert out.read_bytes() == b"original"


def test_headless_export_with_unicode_path(tmp_path: Path) -> None:
    scene = tmp_path / "моя сцена.rt"
    scene.write_bytes(Path(THREE).read_bytes())
    path = tmp_path / "мой кадр.png"
    result = run_cli(
        str(scene), "--width", "89", "--height", "57", "--out", str(path), "--no-window"
    )
    assert result.returncode == 0, result.stderr
    assert not result.stdout
    assert re.fullmatch(
        r"Время построения кадра — [0-9]+\.[0-9]+ с \(89×57\)\n", result.stderr
    )
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert unpack(">II", data[16:24]) == (89, 57)


def test_no_window_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main([THREE, "--width", "2", "--height", "1", "--no-window"]) == 0
    assert list(tmp_path.iterdir()) == []


def test_missing_output_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "missing" / "frame.png"
    assert (
        cli.main(
            [THREE, "--width", "4", "--height", "4", "--out", str(path), "--no-window"]
        )
        == 1
    )
    assert capsys.readouterr().err == (
        f"Error\nНе удалось сохранить PNG «{path}». Папка для сохранения не найдена\n"
    )
    assert not path.exists()


def test_save_before_showing_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "frame.png"
    seen = []

    def window(frame: NDArray[np.uint8], name: str) -> None:
        assert path.is_file()
        seen.append((frame.shape, name))

    monkeypatch.setattr(display, "show_window", window)
    assert cli.main([THREE, "--width", "6", "--height", "4", "--out", str(path)]) == 0
    assert seen == [((4, 6, 3), "three.rt")]


@pytest.mark.parametrize(
    "args,reason",
    [
        ([], "файлу сцены"),
        ([THREE, "--height"], "укажите значение"),
        ([THREE, "--height", "раз"], "целое число"),
        ([THREE, "--width", "-1"], "положительным"),
        ([THREE, "--file"], "Неизвестные параметры"),
        ([THREE, "--no-window=1"], "не принимает значений"),
        ([THREE, "--out", "итог.jpg"], "расширением .png"),
    ],
)
def test_russian_validation(
    args: list[str], reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.arguments(args)
    assert exc.value.code == 2
    text = capsys.readouterr().err
    assert "Ошибка запуска" in text
    assert reason in text


def test_russian_io_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "нет файла.rt"
    assert cli.main([str(missing), "--no-window"]) == 1
    text = capsys.readouterr().err
    assert text.startswith("Error\nФайл или папка не найдены")
    assert missing.name in text


def test_missing_dependency() -> None:
    result = run_cli(THREE, "--no-window", no_site=True)
    assert result.returncode == 1
    assert result.stderr.startswith("Error\nНе установлен пакет numpy")
    assert "pip install -r requirements.txt" in result.stderr
    assert "Traceback" not in result.stderr
