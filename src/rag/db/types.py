"""Shared SQLAlchemy Enum type objects for PostgreSQL native enums.

Defined here (not in ``models.py``) so ``alembic/env.py`` can import them
without pulling in the full model graph, and to avoid circular imports.
"""

from enum import Enum

from sqlalchemy import Enum as SAEnum

from rag.domain.entities import DocumentStatus, JobStatus


def _enum_values(enum_cls: type[Enum]) -> list[str]:
    """Persist StrEnum lowercase values instead of uppercase member names."""
    return [str(member.value) for member in enum_cls]


DOCUMENT_STATUS_ENUM: SAEnum = SAEnum(
    DocumentStatus,
    name="document_status",
    values_callable=_enum_values,
    create_constraint=True,
    validate_strings=True,
)

JOB_STATUS_ENUM: SAEnum = SAEnum(
    JobStatus,
    name="job_status",
    values_callable=_enum_values,
    create_constraint=True,
    validate_strings=True,
)
