"""SQLite-backed temporal fact store for Architecture D (ChronoMem)."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from chronomem.schemas import FactStatus, TemporalFact

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS temporal_facts (
    fact_id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    value TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    valid_from TEXT,
    valid_until TEXT,
    status TEXT NOT NULL,
    is_temporary INTEGER NOT NULL DEFAULT 0,
    supersedes_fact_id TEXT,
    source_turn_id TEXT,
    confidence REAL NOT NULL DEFAULT 1.0,
    raw_text TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_facts_subject_predicate
    ON temporal_facts(subject, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_status
    ON temporal_facts(status);
"""


def _dt_to_iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _iso_to_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class SQLiteTemporalStore:
    """Persists temporal facts with validity intervals, supersession, and status."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteTemporalStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def clear(self) -> None:
        self._conn.execute("DELETE FROM temporal_facts")
        self._conn.commit()

    def upsert_fact(self, fact: TemporalFact) -> None:
        self._conn.execute(
            """
            INSERT INTO temporal_facts (
                fact_id, subject, predicate, value, observed_at,
                valid_from, valid_until, status, is_temporary,
                supersedes_fact_id, source_turn_id, confidence, raw_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fact_id) DO UPDATE SET
                subject = excluded.subject,
                predicate = excluded.predicate,
                value = excluded.value,
                observed_at = excluded.observed_at,
                valid_from = excluded.valid_from,
                valid_until = excluded.valid_until,
                status = excluded.status,
                is_temporary = excluded.is_temporary,
                supersedes_fact_id = excluded.supersedes_fact_id,
                source_turn_id = excluded.source_turn_id,
                confidence = excluded.confidence,
                raw_text = excluded.raw_text
            """,
            (
                fact.fact_id,
                fact.subject,
                fact.predicate,
                fact.value,
                fact.observed_at.isoformat(),
                _dt_to_iso(fact.valid_from),
                _dt_to_iso(fact.valid_until),
                fact.status,
                1 if fact.is_temporary else 0,
                fact.supersedes_fact_id,
                fact.source_turn_id,
                fact.confidence,
                fact.raw_text,
            ),
        )
        self._conn.commit()

    def mark_status(
        self,
        fact_id: str,
        status: FactStatus,
        *,
        valid_until: datetime | None = None,
    ) -> None:
        if valid_until is not None:
            self._conn.execute(
                "UPDATE temporal_facts SET status = ?, valid_until = ? WHERE fact_id = ?",
                (status, valid_until.isoformat(), fact_id),
            )
        else:
            self._conn.execute(
                "UPDATE temporal_facts SET status = ? WHERE fact_id = ?",
                (status, fact_id),
            )
        self._conn.commit()

    def query_facts(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        statuses: tuple[FactStatus, ...] | None = None,
    ) -> list[TemporalFact]:
        clauses: list[str] = []
        params: list[object] = []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM temporal_facts {where} ORDER BY observed_at ASC",
            params,
        ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> TemporalFact:
        return TemporalFact(
            fact_id=row["fact_id"],
            subject=row["subject"],
            predicate=row["predicate"],
            value=row["value"],
            observed_at=datetime.fromisoformat(row["observed_at"]),
            valid_from=_iso_to_dt(row["valid_from"]),
            valid_until=_iso_to_dt(row["valid_until"]),
            status=row["status"],
            is_temporary=bool(row["is_temporary"]),
            supersedes_fact_id=row["supersedes_fact_id"],
            source_turn_id=row["source_turn_id"],
            confidence=float(row["confidence"]),
            raw_text=row["raw_text"],
        )
