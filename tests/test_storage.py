"""Unit tests for SQLiteTemporalStore."""

from __future__ import annotations

from datetime import UTC, datetime

from chronomem.schemas import TemporalFact
from chronomem.storage import SQLiteTemporalStore


def test_sqlite_temporal_store_tracks_supersession_and_temporary_facts() -> None:
    with SQLiteTemporalStore(":memory:") as store:
        f1 = TemporalFact(
            fact_id="f1",
            subject="user",
            predicate="lives_in",
            value="Bhubaneswar",
            observed_at=datetime(2026, 1, 10, tzinfo=UTC),
            valid_from=datetime(2026, 1, 10, tzinfo=UTC),
            status="active",
        )
        f2 = TemporalFact(
            fact_id="f2",
            subject="user",
            predicate="lives_in",
            value="Noida",
            observed_at=datetime(2026, 3, 5, tzinfo=UTC),
            valid_from=datetime(2026, 3, 5, tzinfo=UTC),
            status="active",
            supersedes_fact_id="f1",
        )
        f3 = TemporalFact(
            fact_id="f3",
            subject="user",
            predicate="visiting",
            value="Bengaluru",
            observed_at=datetime(2026, 12, 12, tzinfo=UTC),
            status="temporary",
            is_temporary=True,
        )
        store.upsert_fact(f1)
        store.mark_status("f1", "superseded", valid_until=datetime(2026, 3, 5, tzinfo=UTC))
        store.upsert_fact(f2)
        store.upsert_fact(f3)

        active_home = store.query_facts(
            subject="user", predicate="lives_in", statuses=("active",)
        )
        assert [f.value for f in active_home] == ["Noida"]

        historical_home = store.query_facts(subject="user", predicate="lives_in")
        assert [f.value for f in historical_home] == ["Bhubaneswar", "Noida"]
        assert historical_home[0].status == "superseded"

        temp = store.query_facts(statuses=("temporary",))
        assert len(temp) == 1 and temp[0].is_temporary is True
