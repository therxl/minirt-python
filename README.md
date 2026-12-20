# miniRT — трассировщик лучей

![Сцена с двумя сферами, цилиндром и тенями на плоскости](docs/screenshot.png)

## Описание

miniRT строит изображение по текстовому описанию сцены. Через каждый пиксель камера проводит луч, находит ближайшую поверхность и определяет, виден ли из этой точки источник света. Проект основан на [miniRT школы 42](https://42.fr/le-programme/methode-travail/).

## Установка и запуск

Нужен Python 3.11 или новее. Для вычислений используется NumPy, для окна и записи PNG — pygame. В PowerShell из папки проекта выполните команды ниже.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py scenes/three.rt
```

По умолчанию размер кадра 800 × 600. Для выхода нажмите Esc. Чтобы сохранить изображение без окна, выполните

```powershell
.\.venv\Scripts\python.exe main.py scenes/three.rt --width 800 --height 600 --out image.png --no-window
```

[Формат сцены](docs/SCENE_FORMAT.md) · [Примеры](scenes/)

## Производительность

| Сцена | Размер | Время |
| --- | ---: | ---: |
| `three.rt` | 800 × 600 | 0,203 с |
| `cylinders.rt` | 800 × 600 | 0,295 с |

Медиана пяти запусков на AMD EPYC 9V74, Linux, Python 3.12.16 и NumPy 2.5.5.
