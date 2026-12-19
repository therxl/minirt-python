"""Errors that can be presented directly to the user."""


class RtError(Exception):
    """Base class for miniRT-specific errors."""


class SceneFormatError(RtError, ValueError):
    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        self.message = message
        super().__init__(f"Line {line}: {message}" if line is not None else message)


# Preserve the import used by existing parser clients.
SceneError = SceneFormatError
