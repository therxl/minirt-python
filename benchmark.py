"""Measure repeatable single-frame render times on the reference scenes."""

import argparse
import hashlib
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from minirt.parser import parse_scene_file
from minirt.render import render

SCENES = Path(__file__).resolve().parent / "scenes"
CASES = (
    ("three.rt", 800, 600),
    ("cylinders.rt", 800, 600),
    ("cylinders.rt", 1200, 900),
)


def measure(path: Path, width: int, height: int, runs: int) -> tuple[list[float], str]:
    """Warm up once. Time only render(), then check the raw RGB pixels."""
    if runs < 1:
        raise ValueError("runs must be positive")
    scene = parse_scene_file(path)
    reference = hashlib.sha256(render(scene, width, height)).hexdigest()
    timings = []
    for _ in range(runs):
        start = perf_counter()
        frame = render(scene, width, height)
        timings.append(perf_counter() - start)
        if hashlib.sha256(frame).hexdigest() != reference:
            raise RuntimeError(f"Pixels changed between renders of {path.name}")
        del frame
    return timings, reference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=int, default=5, help="timed frames per case (default 5)"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print(
        f"{platform.system()} | {platform.processor() or platform.machine()} | "
        f"Python {platform.python_version()} | NumPy {np.__version__}"
    )
    print(f"One warm-up and {args.runs} timed renders per case. Times in seconds.")
    for name, width, height in CASES:
        try:
            timings, checksum = measure(SCENES / name, width, height, args.runs)
        except (
            OSError,
            ValueError,
            RuntimeError,
            ArithmeticError,
            MemoryError,
        ) as error:
            print(f"Error\n{name}: {error}", file=sys.stderr)
            return 1
        print(
            f"{name} {width}x{height} | median {median(timings):.4f} | "
            f"min {min(timings):.4f} | max {max(timings):.4f} | RGB {checksum[:16]}",
            flush=True,
        )
        if name == "three.rt" and (width, height) == (800, 600):
            print(
                "3 s target (median): " + ("PASS" if median(timings) <= 3 else "OVER")
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
