"""Вывод изображения через pygame. Для записи PNG видеодрайвер не требуется."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray

from minirt.errors import RtError, describe_error

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

__all__ = ["pygame", "save_png", "show_window"]


def _surface(image: NDArray[np.uint8]) -> pygame.Surface:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Нужен кадр RGB с каналами типа uint8")
    height, width, _ = image.shape
    return pygame.image.frombytes(image.tobytes(), (width, height), "RGB")


def save_png(image: NDArray[np.uint8], path: str | Path) -> None:
    """Заменить файл только после успешной записи всего изображения."""
    target = Path(path)
    if target.suffix.lower() != ".png":
        raise ValueError("Для сохранения укажите файл с расширением .png")
    if target.is_dir():
        raise RtError(
            f"Не удалось сохранить PNG «{target}». Вместо файла указана папка"
        )
    temporary: Path | None = None
    try:
        surface = _surface(image)
        with NamedTemporaryFile(
            dir=target.parent, suffix=".png", delete=False
        ) as stream:
            temporary = Path(stream.name)
            pygame.image.save(surface, stream, "frame.png")
        temporary.replace(target)
    except (OSError, pygame.error) as error:
        if isinstance(error, FileNotFoundError):
            reason = "Папка для сохранения не найдена"
        elif isinstance(error, OSError):
            reason = describe_error(error, show_path=False)
        else:
            reason = "Ошибка кодирования изображения"
        raise RtError(f"Не удалось сохранить PNG «{target}». {reason}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def show_window(image: NDArray[np.uint8], scene_name: str) -> None:
    """Показать кадр и ждать нажатия Esc или закрытия окна."""
    try:
        surface = _surface(image)
        pygame.display.init()
        screen = pygame.display.set_mode(surface.get_size())
        pygame.display.set_caption(f"miniRT | {scene_name}")
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        while True:
            event = pygame.event.wait()
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE) or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return
            if event.type in (pygame.WINDOWEXPOSED, pygame.WINDOWRESTORED):
                screen.blit(surface, (0, 0))
                pygame.display.flip()
    except pygame.error as error:
        raise RtError(
            "Не удалось открыть или обновить окно. Попробуйте запуск с --no-window."
        ) from error
    finally:
        pygame.display.quit()
