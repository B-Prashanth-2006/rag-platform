"""API routes package."""

from __future__ import annotations

from rag.api.routes.documents import router as documents_router
from rag.api.routes.feedback import router as feedback_router
from rag.api.routes.jobs import router as jobs_router
from rag.api.routes.query import router as query_router

__all__ = ["documents_router", "feedback_router", "jobs_router", "query_router"]
