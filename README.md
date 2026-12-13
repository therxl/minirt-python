# miniRT

Ray tracer written in Python and NumPy.

## Requirements

Python 3.11 or newer.

## Installation

python -m pip install -r requirements.txt

## Development checks

```powershell
python -m pytest -v
python -m ruff check .
python -m mypy minirt tests
```

See [scene format](docs/SCENE_FORMAT.md). The parser is implemented;
rendering is not yet implemented.
