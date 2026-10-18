"""Domain errors for the clinic API.

Every clinic failure carries a stable machine-readable ``code``, a
human-readable message and the HTTP status the API renders it with. The
FastAPI app maps these onto the single error shape
``{"error": {"code": ..., "message": ...}}`` (see ``clinic.app``).
"""

from __future__ import annotations


class ClinicError(Exception):
    """A clinic failure with a stable code and HTTP status."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def not_found(code: str, message: str) -> ClinicError:
    """Build a 404 error."""
    return ClinicError(404, code, message)


def conflict(code: str, message: str) -> ClinicError:
    """Build a 409 error."""
    return ClinicError(409, code, message)


def unprocessable(code: str, message: str) -> ClinicError:
    """Build a 422 error."""
    return ClinicError(422, code, message)


def gone(code: str, message: str) -> ClinicError:
    """Build a 410 error."""
    return ClinicError(410, code, message)
