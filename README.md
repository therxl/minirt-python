# miniRT

A ray tracer written in Python and NumPy. The current build parses scene
files, generates camera rays and saves a flat-color PNG of the nearest
surfaces. It supports spheres, planes and finite cylinders with end caps.
Lighting, shadows and the interactive window are still pending.

## Installation

Use Python 3.11 or newer inside a virtual environment.

```powershell
python -m pip install -r requirements.txt
```

## Preview the reference scene

Run from the repository root. The command writes an 800 × 600 image to
the temporary directory and opens it in your default viewer.

```powershell
python -c "from pathlib import Path; from tempfile import gettempdir; from minirt.parser import parse_scene_file; from minirt.render import render_flat; from minirt.display import save_png; save_png(render_flat(parse_scene_file('scenes/three.rt')), Path(gettempdir()) / 'miniRT-MRT-04.png')"
Invoke-Item (Join-Path $env:TEMP 'miniRT-MRT-04.png')
```

## Geometry

- See the [scene format](docs/SCENE_FORMAT.md) and [example scene](scenes/three.rt).
- `PerspectiveCamera.ray_directions()` returns an array of shape (H, W, 3).
- `intersect(ray, shape)` and `nearest_hit(ray, scene.objects)` return a
  hit with distance, point, normal and shape, or `None` on a miss.
- `nearest_hits(origins, directions, scene.objects)` traces N unit directions
  at once. A miss has infinite distance and object index −1. A hit satisfies
  `1e-4 < t < max_distance`. The normal faces the incoming ray.

## Development checks

```powershell
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mypy --strict minirt tests
```
