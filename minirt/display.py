"""Pygame output. Saving a frame does not require opening a window."""

import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


def save_png(image: NDArray[np.uint8], path: str | Path) -> None:
    """Save an RGB frame in row-major (height, width, 3) order."""
    if Path(path).suffix.lower() != ".png":
        raise ValueError("Expected a .png output file")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 frame")
    height, width, _ = image.shape
    surface = pygame.image.frombytes(image.tobytes(), (width, height), "RGB")
    pygame.image.save(surface, str(path))
