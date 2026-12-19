"""miniRT command-line entry point."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np

from minirt.display import save_png, show_window
from minirt.errors import RtError
from minirt.parser import parse_scene_file
from minirt.render import render


def _dimension(value: str) -> int:
    result = int(value)
    if result <= 0 or result > 2**31 - 1:
        raise argparse.ArgumentTypeError("expected a positive 32-bit image dimension")
    return result


def _png_path(value: str) -> Path:
    path = Path(value)
    if path.suffix.lower() != ".png":
        raise argparse.ArgumentTypeError("expected an output file ending in .png")
    return path


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a miniRT scene with diffuse lighting and hard shadows.",
        allow_abbrev=False,
    )
    parser.add_argument("scene", type=Path, metavar="SCENE.rt", help="UTF-8 scene file")
    parser.add_argument(
        "--width", type=_dimension, default=800, help="width in pixels (default 800)"
    )
    parser.add_argument(
        "--height", type=_dimension, default=600, help="height in pixels (default 600)"
    )
    parser.add_argument(
        "--out", type=_png_path, metavar="IMAGE.png", help="save a PNG copy"
    )
    parser.add_argument(
        "--no-window", action="store_true", help="render without opening a window"
    )
    args = parser.parse_args(argv)
    if args.width * args.height > sys.maxsize // 24:
        parser.error("image dimensions exceed the addressable size of the ray array")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    try:
        scene = parse_scene_file(args.scene)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            start = perf_counter()
            frame = render(scene, args.width, args.height)
            elapsed = perf_counter() - start
        if args.out is not None:
            save_png(frame, args.out)
        print(
            f"Render time: {elapsed:.6f} s ({args.width}x{args.height})",
            file=sys.stderr,
        )
        if not args.no_window:
            show_window(frame, args.scene.name)
    except MemoryError:
        print("Error\nNot enough memory. Reduce --width or --height.", file=sys.stderr)
        return 1
    except (RtError, OSError, ValueError, ArithmeticError) as exc:
        print(f"Error\n{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
