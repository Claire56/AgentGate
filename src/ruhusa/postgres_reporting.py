from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from psycopg import Cursor
from psycopg_pool import ConnectionPool

from .approvals import ApprovalRecord
from .audit import AuditEvent
from .postgres import _AUDIT_EVENT_COLUMNS, _audit_event_from_row
from .postgres_approvals import _APPROVAL_COLUMNS, _approval_from_row
from .reporting import ReportWindow


class PostgresReportingReader:
    """Read-only loader of audit events and approvals for ``ruhusa.reporting``.

    Every query runs in a READ ONLY transaction, so PostgreSQL rejects any
    write, and takes no row locks, so dashboards never block audit writers.
    Lazy approval expiry is computed by the reporting functions and is never
    persisted from here.
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @contextmanager
    def _read_only_cursor(self) -> Iterator[Cursor]:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SET TRANSACTION READ ONLY")
                    yield cur

    def audit_events(self, window: ReportWindow) -> tuple[AuditEvent, ...]:
        with self._read_only_cursor() as cur:
            cur.execute(
                f"""
                SELECT {_AUDIT_EVENT_COLUMNS}
                FROM ruhusa_audit_events
                WHERE created_at >= %s AND created_at < %s
                ORDER BY sequence
                """,
                (window.start, window.end),
            )
            rows = cur.fetchall()
        return tuple(_audit_event_from_row(row) for row in rows)

    def approvals_requested(self, window: ReportWindow) -> tuple[ApprovalRecord, ...]:
        with self._read_only_cursor() as cur:
            cur.execute(
                f"""
                SELECT {_APPROVAL_COLUMNS}
                FROM ruhusa_approvals
                WHERE requested_at >= %s AND requested_at < %s
                ORDER BY requested_at, approval_id
                """,
                (window.start, window.end),
            )
            rows = cur.fetchall()
        return tuple(_approval_from_row(row) for row in rows)

    def open_approvals(self) -> tuple[ApprovalRecord, ...]:
        """Approvals stored as pending or approved, including lazily expired rows."""
        with self._read_only_cursor() as cur:
            cur.execute(
                f"""
                SELECT {_APPROVAL_COLUMNS}
                FROM ruhusa_approvals
                WHERE state IN ('pending', 'approved')
                ORDER BY requested_at, approval_id
                """
            )
            rows = cur.fetchall()
        return tuple(_approval_from_row(row) for row in rows)
