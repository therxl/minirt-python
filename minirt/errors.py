class SceneError(ValueError):
    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        self.message = message

        if line is not None:
            super().__init__(f"Line {line}: {message}")
        else:
            super().__init__(message)
