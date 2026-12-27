"""Optional record of past checks in a Supabase database."""

from __future__ import annotations

import os
from typing import Any

from .schemas import Verification

TABLE = "checks"


class HistoryError(RuntimeError):
    """The database could not be reached or refused the request."""


def to_row(result: Verification, model: str) -> dict[str, Any]:
    return {
        "question": result.question,
        "original_answer": result.original_answer,
        "final_answer": result.final_answer,
        # Passage texts are already in the document set, so only their ids are stored.
        "claims": [c.model_dump(mode="json", exclude={"passages"}) for c in result.claims],
        "edits": [e.model_dump() for e in result.edits],
        "rejected_edits": [e.model_dump() for e in result.rejected_edits],
        "model": model,
        "seconds": sum(result.seconds.values()),
        "cost_usd": result.usage.cost_usd,
    }


class History:
    def __init__(self, client: Any):
        self.client = client

    def save(self, result: Verification, model: str, visitor: str | None = None) -> None:
        row = {"visitor": visitor, **to_row(result, model)}
        self._run(self.client.table(TABLE).insert(row, returning="minimal"))

    def recent(self, visitor: str, limit: int = 20) -> list[dict]:
        """The latest checks of one visitor. Nobody is shown what others asked."""
        query = self.client.table(TABLE).select("*").eq("visitor", visitor).order("created_at", desc=True).limit(limit)
        return self._run(query).data

    @staticmethod
    def _run(query):
        import httpx
        from postgrest.exceptions import APIError

        try:
            return query.execute()
        except APIError as error:
            raise HistoryError(f"Supabase refused the request: {error.message}") from error
        except httpx.HTTPError as error:
            raise HistoryError(f"Could not reach Supabase: {error}") from error


def build_history() -> History | None:
    """Connect when SUPABASE_URL and SUPABASE_SECRET_KEY are set. Otherwise nothing is stored."""
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SECRET_KEY")
    if not url and not key:
        return None
    if not url or not key:
        raise ValueError("Set both SUPABASE_URL and SUPABASE_SECRET_KEY, or neither.")

    from supabase import create_client

    return History(create_client(url, key))
