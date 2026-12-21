"""Local web UI: FastAPI backend plus a built React frontend (see frontend/)."""

from .app import create_app

__all__ = ["create_app"]
