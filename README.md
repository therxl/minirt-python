# miniRT — трассировщик лучей

![Сцена с двумя сферами, цилиндром и тенями на плоскости](docs/screenshot.png)

Учебный проект на Python и NumPy по мотивам [miniRT школы 42](https://42.fr/le-programme/methode-travail/). Программа читает описание сцены из файла и строит изображение. Для каждого пикселя она определяет, какой объект виден из камеры и попадает ли на него свет.

## Запуск

В PowerShell из папки проекта выполните команды ниже. Понадобится Python 3.11 или новее.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py scenes/three.rt
```

**Esc** закрывает окно. Чтобы сохранить кадр без окна, добавьте `--out image.png --no-window`. Размер можно задать параметрами `--width` и `--height`.

[Формат сцены](docs/SCENE_FORMAT.md) · [Примеры](scenes/)

## Время построения

| Сцена | Размер | Время |
| --- | ---: | ---: |
| `three.rt` | 800 × 600 | 0,203 с |
| `cylinders.rt` | 800 × 600 | 0,295 с |

Медиана пяти запусков на AMD EPYC 9V74, Linux, Python 3.12.16 и NumPy 2.5.5.
