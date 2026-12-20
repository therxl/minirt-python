"""Сообщения об ошибках, которые можно показать пользователю."""

import errno


class RtError(Exception):
    """Общий класс ошибок miniRT."""


class SceneFormatError(RtError, ValueError):
    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        self.message = message
        super().__init__(f"Строка {line} — {message}" if line is not None else message)


# Прежнее имя оставлено для совместимости с кодом, который использует парсер.
SceneError = SceneFormatError


def describe_error(error: Exception, *, show_path: bool = True) -> str:
    """Объяснить ошибку без зависимости от языка операционной системы."""
    if isinstance(error, MemoryError):
        return "Не хватает памяти. Уменьшите ширину или высоту кадра."
    if isinstance(error, OSError):
        if isinstance(error, FileNotFoundError):
            reason = "Файл или папка не найдены"
        elif isinstance(error, PermissionError):
            reason = "Нет доступа к файлу или папке"
        elif isinstance(error, IsADirectoryError):
            reason = "Вместо файла указана папка"
        elif isinstance(error, NotADirectoryError):
            reason = "Часть пути не является папкой"
        elif isinstance(error, FileExistsError):
            reason = "Файл с таким именем уже существует"
        elif error.errno == errno.ENOSPC:
            reason = "На диске нет свободного места"
        else:
            reason = "Ошибка чтения или записи"
            if error.errno is not None:
                reason += f" (код {error.errno})"
        return (
            f"{reason} — {error.filename}" if show_path and error.filename else reason
        )
    if isinstance(error, ArithmeticError):
        return "Ошибка вычислений. Проверьте координаты и размеры объектов."
    return str(error) or "Не удалось построить кадр."
