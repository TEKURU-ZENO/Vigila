"""Typed domain exceptions and FastAPI centralized error handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class VigiliaError(Exception):
    """Base exception for all VIGILIA domain errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "VIGILIA_INTERNAL_ERROR"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AuthenticationError(VigiliaError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "AUTHENTICATION_FAILED"


class AuthorizationError(VigiliaError):
    status_code = status.HTTP_403_FORBIDDEN
    error_code = "AUTHORIZATION_DENIED"


class NotFoundError(VigiliaError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "RESOURCE_NOT_FOUND"


class ConflictError(VigiliaError):
    status_code = status.HTTP_409_CONFLICT
    error_code = "RESOURCE_CONFLICT"


class SafetyInvariantError(VigiliaError):
    status_code = status.HTTP_403_FORBIDDEN
    error_code = "SAFETY_INVARIANT_VIOLATION"


class SchemaValidationError(VigiliaError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    error_code = "SCHEMA_VALIDATION_ERROR"


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized JSON exception handlers on the FastAPI app."""

    @app.exception_handler(VigiliaError)
    async def handle_vigilia_error(request: Request, exc: VigiliaError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "details": exc.details,
                    "request_id": request_id,
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected internal error occurred.",
                    "details": {"type": type(exc).__name__},
                    "request_id": request_id,
                }
            },
        )
