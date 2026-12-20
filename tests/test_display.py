from pathlib import Path

import numpy as np
import pytest

from minirt import display
from minirt.errors import RtError

FRAME = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [6, 7, 8]]], dtype=np.uint8)


def test_failed_png_encoding_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "frame.png"
    target.write_bytes(b"original")

    def fail(*args: object) -> None:
        raise display.pygame.error("ошибка кодирования в тесте")

    monkeypatch.setattr(display.pygame.image, "save", fail)
    with pytest.raises(RtError, match="Не удалось сохранить PNG"):
        display.save_png(FRAME, target)
    assert target.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("event", ["escape", "quit", "close"])
def test_window_exits_and_cleans_up(
    event: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg = display.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    real_wait = pg.event.wait
    real_flip = pg.display.flip
    flips = []

    def flip() -> None:
        real_flip()
        screen = pg.display.get_surface()
        assert screen is not None
        assert pg.display.get_caption()[0] == "miniRT | three.rt"
        assert pg.image.tobytes(screen, "RGB") == FRAME.tobytes()
        flips.append(1)
        if len(flips) == 1:
            pg.event.clear()
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_x))
            pg.event.post(pg.event.Event(pg.MOUSEMOTION, pos=(1, 0), rel=(1, 0)))
            pg.event.post(pg.event.Event(pg.WINDOWMOVED, x=4, y=12))
            pg.event.post(pg.event.Event(pg.WINDOWRESTORED))
            pg.event.post(pg.event.Event(pg.WINDOWEXPOSED))
            if event == "escape":
                pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE))
            else:
                pg.event.post(
                    pg.event.Event(pg.QUIT if event == "quit" else pg.WINDOWCLOSE)
                )

    def wait() -> object:
        received = real_wait(1000)
        assert received.type != pg.NOEVENT, "окно не обработало событие выхода"
        return received

    monkeypatch.setattr(pg.display, "flip", flip)
    monkeypatch.setattr(pg.event, "wait", wait)
    display.show_window(FRAME, "three.rt")
    assert len(flips) >= 3
    assert not pg.display.get_init()


def test_output_path_is_directory(tmp_path: Path) -> None:
    target = tmp_path / "снимок.png"
    target.mkdir()
    with pytest.raises(RtError, match="Вместо файла указана папка"):
        display.save_png(FRAME, target)
    assert target.is_dir()
    assert list(tmp_path.iterdir()) == [target]
