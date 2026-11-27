"""Feedback route for rating answers."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from rag.api.deps import get_query_log_repo
from rag.api.rate_limit import check_rate_limit
from rag.api.schemas import FeedbackRequest, FeedbackResponse
from rag.domain.interfaces import QueryLogRepository

router = APIRouter(
    prefix="/feedback",
    tags=["feedback"],
    dependencies=[Depends(check_rate_limit)],
)


@router.post(
    "",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit feedback on a query answer",
    description="Record user feedback ('up' or 'down' and optional comment) for a past query log.",
)
def submit_feedback(
    request: FeedbackRequest,
    query_log_repo: Annotated[QueryLogRepository, Depends(get_query_log_repo)],
) -> FeedbackResponse:
    """Submit user feedback for a query response."""
    feedback_text = (
        f"{request.feedback}: {request.comment}" if request.comment else request.feedback
    )
    query_log_repo.add_feedback(request.query_log_id, feedback_text)
    return FeedbackResponse(status="ok")
