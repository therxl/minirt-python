"""Запуск miniRT из командной строки."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from minirt.cli import CommandParser, positive_integer
from minirt.errors import RtError, describe_error
from minirt.parser import parse_scene_file


def _dimension(value: str) -> int:
    result = positive_integer(value)
    if result > 2**31 - 1:
        raise argparse.ArgumentTypeError(
            "размер не должен превышать 2 147 483 647 пикселей"
        )
    return result


def _png_path(value: str) -> Path:
    path = Path(value)
    if path.suffix.lower() != ".png":
        raise argparse.ArgumentTypeError("укажите файл с расширением .png")
    return path


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = CommandParser(
        "Построить изображение сцены miniRT с освещением и жёсткими тенями."
    )
    parser.epilog = "Сохранить кадр без окна можно командой python main.py scenes/three.rt --out image.png --no-window"
    scene = parser.add_argument_group("Сцена")
    scene.add_argument(
        "scene", type=Path, metavar="СЦЕНА.rt", help="путь к файлу в кодировке UTF-8"
    )
    options = parser.options
    options.add_argument(
        "--width",
        metavar="Ш",
        type=_dimension,
        default=800,
        help="ширина кадра в пикселях (по умолчанию %(default)s)",
    )
    options.add_argument(
        "--height",
        metavar="В",
        type=_dimension,
        default=600,
        help="высота кадра в пикселях (по умолчанию %(default)s)",
    )
    options.add_argument(
        "--out",
        type=_png_path,
        metavar="КАДР.png",
        help="сохранить изображение в формате PNG",
    )
    options.add_argument(
        "--no-window",
        action="store_true",
        help="построить кадр без открытия окна",
    )
    args = parser.parse_args(argv)
    if args.width * args.height > sys.maxsize // 24:
        parser.error("Размеры кадра превышают допустимый объём памяти для лучей")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    try:
        scene = parse_scene_file(args.scene)
        import numpy as np

        from minirt.render import render

        if args.out is not None or not args.no_window:
            from minirt import display

        with np.errstate(over="raise", divide="raise", invalid="raise"):
            start = perf_counter()
            frame = render(scene, args.width, args.height)
            elapsed = perf_counter() - start
        if args.out is not None:
            display.save_png(frame, args.out)
        print(
            f"Время построения кадра — {elapsed:.6f} с ({args.width}×{args.height})",
            file=sys.stderr,
        )
        if not args.no_window:
            display.show_window(frame, args.scene.name)
    except ModuleNotFoundError as exc:
        if exc.name not in {"pygame", "numpy"}:
            raise
        print(
            f"Error\nНе установлен пакет {exc.name}. Выполните python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    except (RtError, OSError, ValueError, ArithmeticError, MemoryError) as exc:
        # Первая строка задана форматом проверки лабораторной работы.
        print(f"Error\n{describe_error(exc)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
