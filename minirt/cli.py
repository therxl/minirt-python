"""Общие правила для команд запуска и измерения скорости."""

import argparse
import sys
from typing import NoReturn


class CommandParser(argparse.ArgumentParser):
    """Показывает справку и ошибки аргументов на русском языке."""

    def __init__(self, description: str) -> None:
        super().__init__(description=description, add_help=False, allow_abbrev=False)
        self.options = self.add_argument_group("Параметры")
        self.options.add_argument(
            "-h",
            "--help",
            action="help",
            help="показать эту справку и выйти",
        )

    @staticmethod
    def _usage(text: str) -> str:
        # Стандартный заголовок зависит от языка установленного Python.
        _, _, command = text.partition(": ")
        return "Запуск\n  " + command if command else text

    def format_usage(self) -> str:
        return self._usage(super().format_usage())

    def format_help(self) -> str:
        return self._usage(super().format_help())

    def error(self, message: str) -> NoReturn:
        if message.startswith("unrecognized arguments: "):
            message = (
                "Неизвестные параметры или лишние значения — "
                + message.split(": ", 1)[1]
            )
        elif message.startswith("the following arguments are required:"):
            message = "Укажите путь к файлу сцены с расширением .rt"
        elif message.startswith("argument "):
            option, _, reason = message.removeprefix("argument ").partition(": ")
            if reason == "expected one argument":
                reason = "укажите значение параметра"
            elif reason.startswith("ignored explicit argument"):
                reason = "этот параметр не принимает значений"
            message = f"{option} — {reason}"
        self.print_usage(sys.stderr)
        self.exit(2, f"Ошибка запуска — {message}\n")


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("требуется целое число") from None
    if number < 1:
        raise argparse.ArgumentTypeError("число должно быть положительным")
    return number
