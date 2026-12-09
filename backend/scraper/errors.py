"""Errors raised by scrapers. `code` is machine-readable; `message` is shown to the user."""


class ScrapeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
