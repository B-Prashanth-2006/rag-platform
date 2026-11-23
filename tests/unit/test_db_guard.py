"""Unit test verifying the autouse database access guard."""

from __future__ import annotations

import pytest
import sqlalchemy

from rag.db.engine import engine
from rag.db.session import get_session


def test_guard_blocks_engine_connect() -> None:
    with pytest.raises(RuntimeError, match="unit tests must not touch a database"):
        engine.connect()


def test_guard_blocks_engine_raw_connection() -> None:
    with pytest.raises(RuntimeError, match="unit tests must not touch a database"):
        engine.raw_connection()


def test_guard_blocks_create_engine() -> None:
    with pytest.raises(RuntimeError, match="unit tests must not touch a database"):
        sqlalchemy.create_engine("postgresql+psycopg://user:pass@localhost:5432/db")


def test_guard_blocks_get_session() -> None:
    with (
        pytest.raises(RuntimeError, match="unit tests must not touch a database"),
        get_session(),
    ):
        pass
