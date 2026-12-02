"""PostgreSQL read model for the dashboard.

``PostgresReportingReader`` loads audit events and approval records for the
pure metrics in ``ruhusa.reporting``. It must be strictly read-only: reading
must not extend or alter the audit chain, and must not persist lazy approval
expiry.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")

from ruhusa.approvals import ApprovalRecord, ApprovalState  # noqa: E402
from ruhusa.invocations import InvocationRecord, compute_arguments_digest  # noqa: E402
from ruhusa.models import (  # noqa: E402
    AuthorizationDecision,
    AuthorizationRequest,
    DecisionEffect,
    Principal,
    TaskContext,
)
from ruhusa.postgres import (  # noqa: E402
    PostgresApprovalStore,
    PostgresAuditLog,
    PostgresInvocationStore,
    create_postgres_pool,
    initialize_postgres_schema,
)
from ruhusa.postgres_reporting import PostgresReportingReader  # noqa: E402
from ruhusa.reporting import (  # noqa: E402
    DecisionSummary,
    DenyCategory,
    DenyCategoryCount,
    ReportingSource,
    ReportWindow,
    approval_queue,
    deny_breakdown,
    summarize_decisions,
)

TEST_DSN = os.getenv("RUHUSA_TEST_POSTGRES_DSN")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(TEST_DSN is None, reason="RUHUSA_TEST_POSTGRES_DSN is not configured"),
]


@pytest.fixture
def pool():
    assert TEST_DSN is not None
    pool = create_postgres_pool(TEST_DSN, min_size=1, max_size=4)
    initialize_postgres_schema(pool)

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE ruhusa_approvals")
            cur.execute("TRUNCATE TABLE ruhusa_audit_events")
            cur.execute(
                """
                UPDATE ruhusa_audit_chain
                SET last_sequence = 0, last_hash = 'GENESIS', updated_at = CURRENT_TIMESTAMP
                WHERE singleton = TRUE
                """
            )

    try:
        yield pool
    finally:
        pool.close()


def _request(*, principal_id: str = "agent-1") -> AuthorizationRequest:
    return AuthorizationRequest(
        principal=Principal(principal_id),
        action="refund",
        resource="account/123",
        arguments={"amount": 50},
        task=TaskContext(
            task_id="task-1",
            initiated_by="user-1",
            purpose="test",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        ),
    )


def _append(log: PostgresAuditLog, effect: DecisionEffect, reason: str, **kwargs) -> None:
    log.append(_request(**kwargs), AuthorizationDecision(effect, reason, policy_id="policy-1"))


def _around_now() -> ReportWindow:
    now = datetime.now(UTC)
    return ReportWindow(start=now - timedelta(minutes=5), end=now + timedelta(minutes=5))


def _register_invocation(store: PostgresInvocationStore, now: datetime) -> str:
    invocation_id = f"inv-{uuid4().hex}"
    store.register(
        InvocationRecord(
            invocation_id=invocation_id,
            invoking_principal_id="gateway",
            executing_principal_id="agent-1",
            task_id="task-1",
            action="refund",
            resource="account/123",
            arguments_digest=compute_arguments_digest({"amount": 50}),
            tool_id="refund-tool",
            implementation_id="refund-tool@sha256:test",
            recorded_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    return invocation_id


def _create_approval(
    pool,
    *,
    requested_at: datetime,
    expires_at: datetime,
) -> ApprovalRecord:
    invocation_id = _register_invocation(PostgresInvocationStore(pool), requested_at)
    return PostgresApprovalStore(pool).create(
        ApprovalRecord(
            approval_id=f"approval-{uuid4().hex}",
            invocation_id=invocation_id,
            task_id="task-1",
            requested_at=requested_at,
            expires_at=expires_at,
        )
    )


def _stored_state(pool, approval_id: str) -> str:
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT state FROM ruhusa_approvals WHERE approval_id = %s", (approval_id,))
            row = cur.fetchone()
    assert row is not None
    return row[0]


def _chain_head(pool) -> tuple[int, str]:
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT last_sequence, last_hash FROM ruhusa_audit_chain WHERE singleton = TRUE"
            )
            row = cur.fetchone()
    assert row is not None
    return int(row[0]), str(row[1])


def test_reader_satisfies_reporting_source(pool) -> None:
    assert isinstance(PostgresReportingReader(pool), ReportingSource)


# ---------------------------------------------------------------------------
# Audit events
# ---------------------------------------------------------------------------


def test_reader_returns_audit_events_in_chain_order(pool) -> None:
    log = PostgresAuditLog(pool)
    _append(log, DecisionEffect.ALLOW, "allowed by policy")
    _append(log, DecisionEffect.DENY, "action outside delegated scope")
    _append(log, DecisionEffect.REQUIRE_APPROVAL, "refund needs review")

    events = PostgresReportingReader(pool).audit_events(_around_now())

    assert [event.effect for event in events] == ["allow", "deny", "require_approval"]


def test_reader_excludes_audit_events_outside_window(pool) -> None:
    _append(PostgresAuditLog(pool), DecisionEffect.DENY, "task expired")
    past = datetime.now(UTC) - timedelta(days=1)

    events = PostgresReportingReader(pool).audit_events(
        ReportWindow(start=past - timedelta(hours=1), end=past)
    )

    assert events == ()


def test_decision_and_deny_metrics_from_postgres(pool) -> None:
    log = PostgresAuditLog(pool)
    for _ in range(3):
        _append(log, DecisionEffect.ALLOW, "allowed by policy")
    _append(log, DecisionEffect.DENY, "delegation grant g1 is revoked", principal_id="agent-2")
    _append(log, DecisionEffect.DENY, "no policy matched; default deny", principal_id="agent-2")
    _append(log, DecisionEffect.DENY, "no policy matched; default deny")
    _append(log, DecisionEffect.REQUIRE_APPROVAL, "refund needs review")

    window = _around_now()
    events = PostgresReportingReader(pool).audit_events(window)

    assert summarize_decisions(events, window) == DecisionSummary(
        allowed=3, denied=3, require_approval=1
    )
    assert deny_breakdown(events, window) == (
        DenyCategoryCount(DenyCategory.NO_POLICY_MATCHED, 2),
        DenyCategoryCount(DenyCategory.GRANT_REVOKED, 1),
    )


def test_reading_audit_events_leaves_the_chain_unchanged(pool) -> None:
    log = PostgresAuditLog(pool)
    _append(log, DecisionEffect.ALLOW, "allowed by policy")
    _append(log, DecisionEffect.DENY, "task expired")
    before = _chain_head(pool)

    PostgresReportingReader(pool).audit_events(_around_now())

    assert _chain_head(pool) == before
    assert log.verify_chain()


# ---------------------------------------------------------------------------
# Approvals
# ---------------------------------------------------------------------------


def test_reader_returns_approvals_requested_in_window(pool) -> None:
    now = datetime.now(UTC)
    inside = _create_approval(
        pool, requested_at=now - timedelta(minutes=1), expires_at=now + timedelta(hours=1)
    )
    _create_approval(
        pool, requested_at=now - timedelta(days=1), expires_at=now + timedelta(hours=1)
    )

    records = PostgresReportingReader(pool).approvals_requested(_around_now())

    assert [record.approval_id for record in records] == [inside.approval_id]


def test_open_approvals_include_rows_stored_as_pending_past_expiry(pool) -> None:
    now = datetime.now(UTC)
    live = _create_approval(
        pool, requested_at=now - timedelta(minutes=10), expires_at=now + timedelta(hours=1)
    )
    stale = _create_approval(
        pool, requested_at=now - timedelta(hours=2), expires_at=now - timedelta(hours=1)
    )
    rejected = _create_approval(
        pool, requested_at=now - timedelta(minutes=10), expires_at=now + timedelta(hours=1)
    )
    PostgresApprovalStore(pool).reject(rejected.approval_id, rejected_by="human:reviewer")

    records = PostgresReportingReader(pool).open_approvals()

    assert {record.approval_id for record in records} == {live.approval_id, stale.approval_id}
    assert approval_queue(records, now=now).pending == 1


def test_reading_approvals_does_not_persist_lazy_expiry(pool) -> None:
    now = datetime.now(UTC)
    stale = _create_approval(
        pool, requested_at=now - timedelta(hours=2), expires_at=now - timedelta(hours=1)
    )
    reader = PostgresReportingReader(pool)

    reader.open_approvals()
    reader.approvals_requested(
        ReportWindow(start=now - timedelta(hours=3), end=now + timedelta(minutes=1))
    )

    assert _stored_state(pool, stale.approval_id) == ApprovalState.PENDING.value
