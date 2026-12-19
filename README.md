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

## Performance

```powershell
& .\.venv\Scripts\python.exe benchmark.py --runs 5
```

The benchmark runs the three cases below, warms up each scene once and
reports the median, minimum and maximum render time. It checks every RGB
frame against the warm-up and prints the first 16 hexadecimal digits of
its SHA-256 digest. Parsing, hashing, PNG encoding and the window are
outside the timer. The lab target is 3 seconds for `three.rt` at 800 × 600.

Measurements used Linux on AMD EPYC 9V74, Python 3.12.16 and NumPy 2.5.5.
For each version and case, a fresh process ran one warm-up and five timed
renders. The two time columns show medians. Peak resident memory (RSS)
was measured separately for each process with `resource.getrusage` on
Linux. The portable benchmark prints timings and image hashes only.

| Scene | Pixels | MRT-06 | MRT-07 | Peak RSS before | Peak RSS after |
| --- | --- | ---: | ---: | ---: | ---: |
| `three.rt` | 800 × 600 | 0.4585 s | 0.1947 s | 214.0 MiB | 33.3 MiB |
| `cylinders.rt` | 800 × 600 | 0.7976 s | 0.2792 s | 238.0 MiB | 33.9 MiB |
| `cylinders.rt` | 1200 × 900 | 1.7693 s | 0.6441 s | 503.1 MiB | 35.5 MiB |

All three RGB images matched the previous version byte for byte on this
machine. The renderer processes horizontal bands using the original pixel
coordinates and field of view. A bounding sphere rules out rays that miss
finite objects. Shadow rays only test visibility, skipping surface point
and normal construction.

The camera is fixed by the `C` line in the scene. The window reuses the same
image when moved or restored.

## Development checks

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m ruff format --check .
& .\.venv\Scripts\python.exe -m mypy --strict minirt main.py benchmark.py tests
```
