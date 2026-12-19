# miniRT

![Reference scene with diffuse lighting and hard shadows](docs/screenshot.png)

This Python and NumPy ray tracer reads a scene, projects camera rays and
saves an RGB image. It supports spheres, planes and capped cylinders.
The current renderer uses ambient light and the first point light in the
scene. You can view the result in a pygame window or save it without a display.

## Installation

Use Python 3.11 or newer inside a virtual environment.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

In PowerShell, run these commands from the repository root. Press Esc or
close the window to exit. The window uses the image dimensions, which
default to 800 × 600.

```powershell
& .\.venv\Scripts\python.exe main.py scenes/three.rt
```

Save a PNG without opening a window. The output folder must already exist.

```powershell
& .\.venv\Scripts\python.exe main.py scenes/cylinders.rt --width 960 --height 540 --out "$env:TEMP\miniRT.png" --no-window
Invoke-Item "$env:TEMP\miniRT.png"
```

With a virtual environment activated, `python main.py scenes/three.rt` also
works. Use `python main.py --help` for the available options.

| Option | Effect |
| --- | --- |
| `--width W`, `--height H` | Set positive image dimensions in pixels. |
| `--out NAME.png` | Write the image before opening the window. An existing image is replaced after encoding succeeds. |
| `--no-window` | Skip display initialization. Without `--out` this runs only the render and timing. |

Render time goes to stderr in seconds and excludes parsing, output and the
window event loop. The exit code is 0 on success, 1 for a scene, file,
rendering or display error, and 2 for invalid arguments. Errors in the scene
produce a line containing `Error` followed by the reason and a line number
when one is available.

## Lighting

`minirt.render.render(scene, width, height)` returns a uint8 array of shape
(height, width, 3). The background is black. Each visible surface receives
ambient light plus a diffuse contribution proportional to the cosine between
the normal and the direction toward the light. The renderer multiplies the
light and surface colors per channel and clamps the sum before rounding.

A shadow ray starts slightly above the surface and ends at the light.
An obstruction removes only the diffuse term. Use `render(..., shadows=False)`
to compare with the same lighting and no occlusion, or `render_flat(...)`
to inspect the original surface colors.

## Geometry

- See the [scene format](docs/SCENE_FORMAT.md) and [example scene](scenes/three.rt).
- `PerspectiveCamera.ray_directions()` returns an array of shape (H, W, 3).
- `intersect(ray, shape)` and `nearest_hit(ray, scene.objects)` return a
  hit with distance, point, normal and shape, or `None` on a miss.
- `nearest_hits(origins, directions, scene.objects)` traces N unit directions
  at once. A miss has infinite distance and object index −1. A hit satisfies
  `1e-4 < t < max_distance`. The normal faces the incoming ray.

## Render times

Median of five consecutive calls to `render` after one warm-up, measured with
`time.perf_counter` in a Linux environment on AMD EPYC 9V74, Python 3.12.16,
NumPy 2.5.5. Parsing and PNG encoding are excluded.

| Scene | Resolution | Time with shadows |
| --- | --- | --- |
| `scenes/three.rt` | 800 × 600 | 0.436 s |
| `scenes/cylinders.rt` | 800 × 600 | 0.956 s |

## Development checks

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m ruff format --check .
& .\.venv\Scripts\python.exe -m mypy --strict minirt main.py tests
```
