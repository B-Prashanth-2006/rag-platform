"""API routes package."""

from __future__ import annotations

from rag.api.routes.documents import router as documents_router
from rag.api.routes.jobs import router as jobs_router

__all__ = ["documents_router", "jobs_router"]
