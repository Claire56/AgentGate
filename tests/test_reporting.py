"""Dashboard reporting metrics: decisions, denials, and human approvals.

These tests define the contract for ``ruhusa.reporting``. Reporting is a
read-only view over audit events and approval records; it must never change
security state and must not depend on PostgreSQL.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ruhusa.approvals import ApprovalRecord, ApprovalState
from ruhusa.audit import AuditEvent
from ruhusa.reporting import (
    ApprovalOutcomes,
    ApprovalQueue,
    DecisionBucket,
    DecisionSummary,
    DenyCategory,
    DenyCategoryCount,
    ReportWindow,
    approval_outcomes,
    approval_queue,
    classify_deny_reason,
    decision_buckets,
    deny_breakdown,
    effective_approval_state,
    summarize_decisions,
    top_denied_principals,
)

NOW = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)
WINDOW = ReportWindow(start=NOW - timedelta(hours=1), end=NOW)


def _event(
    effect: str,
    *,
    at: datetime,
    reason: str = "policy reason",
    principal_id: str = "agent-1",
    action: str = "refund",
    index: int = 0,
) -> AuditEvent:
    return AuditEvent(
        audit_id=f"audit-{index}",
        timestamp=at.isoformat(),
        principal_id=principal_id,
        task_id="task-1",
        action=action,
        resource="account/123",
        arguments={},
        effect=effect,
        reason=reason,
        policy_id="policy-1",
        previous_hash="GENESIS",
        event_hash=f"hash-{index}",
    )


def _events(*specs: tuple[str, datetime]) -> list[AuditEvent]:
    return [_event(effect, at=at, index=i) for i, (effect, at) in enumerate(specs)]


def _approval(
    *,
    requested_at: datetime,
    expires_at: datetime | None = None,
    state: ApprovalState = ApprovalState.PENDING,
    approved_at: datetime | None = None,
    rejected_at: datetime | None = None,
    revoked_at: datetime | None = None,
    consumed_at: datetime | None = None,
    approval_id: str = "approval-1",
) -> ApprovalRecord:
    return ApprovalRecord(
        approval_id=approval_id,
        invocation_id=f"inv-{approval_id}",
        task_id="task-1",
        requested_at=requested_at,
        expires_at=expires_at or requested_at + timedelta(hours=2),
        state=state,
        approved_by="human:reviewer" if approved_at else None,
        approved_at=approved_at,
        rejected_by="human:reviewer" if rejected_at else None,
        rejected_at=rejected_at,
        revoked_by="human:security" if revoked_at else None,
        revoked_at=revoked_at,
        consumed_at=consumed_at,
        consumed_claim_id="claim-1" if consumed_at else None,
        consumed_attempt=1 if consumed_at else None,
    )


# ---------------------------------------------------------------------------
# Report window
# ---------------------------------------------------------------------------


def test_window_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone"):
        ReportWindow(start=datetime(2026, 11, 23, 11, 0), end=NOW)


@pytest.mark.parametrize("end", [NOW, NOW - timedelta(minutes=1)])
def test_window_rejects_empty_or_reversed_ranges(end: datetime) -> None:
    with pytest.raises(ValueError, match="start"):
        ReportWindow(start=NOW, end=end)


def test_window_is_half_open() -> None:
    events = _events(
        ("allow", WINDOW.start),
        ("allow", WINDOW.end),
        ("allow", WINDOW.start - timedelta(seconds=1)),
    )

    assert summarize_decisions(events, WINDOW).allowed == 1


# ---------------------------------------------------------------------------
# Decision summary: allowed, denied, needs human approval
# ---------------------------------------------------------------------------


def test_summary_counts_each_effect_separately() -> None:
    at = NOW - timedelta(minutes=5)
    events = _events(
        ("allow", at),
        ("allow", at),
        ("allow", at),
        ("deny", at),
        ("deny", at),
        ("require_approval", at),
    )

    summary = summarize_decisions(events, WINDOW)

    assert summary == DecisionSummary(allowed=3, denied=2, require_approval=1)
    assert summary.total == 6


def test_require_approval_is_not_counted_as_allowed() -> None:
    events = _events(("require_approval", NOW - timedelta(minutes=1)))

    summary = summarize_decisions(events, WINDOW)

    assert summary.allowed == 0
    assert summary.require_approval == 1


def test_deny_rate_is_denied_over_all_decisions() -> None:
    at = NOW - timedelta(minutes=5)
    events = _events(("allow", at), ("deny", at), ("deny", at), ("require_approval", at))

    assert summarize_decisions(events, WINDOW).deny_rate == pytest.approx(0.5)


def test_deny_rate_is_none_without_decisions() -> None:
    summary = summarize_decisions([], WINDOW)

    assert summary == DecisionSummary(allowed=0, denied=0, require_approval=0)
    assert summary.deny_rate is None


def test_unknown_effect_fails_loudly() -> None:
    events = _events(("maybe", NOW - timedelta(minutes=1)))

    with pytest.raises(ValueError, match="effect"):
        summarize_decisions(events, WINDOW)


# ---------------------------------------------------------------------------
# Decisions over time
# ---------------------------------------------------------------------------


def test_buckets_are_ordered_and_zero_filled() -> None:
    events = _events(
        ("allow", WINDOW.start + timedelta(minutes=1)),
        ("deny", WINDOW.start + timedelta(minutes=2)),
        ("require_approval", WINDOW.start + timedelta(minutes=45)),
    )

    buckets = decision_buckets(events, WINDOW, bucket=timedelta(minutes=15))

    assert buckets == (
        DecisionBucket(start=WINDOW.start, allowed=1, denied=1, require_approval=0),
        DecisionBucket(
            start=WINDOW.start + timedelta(minutes=15), allowed=0, denied=0, require_approval=0
        ),
        DecisionBucket(
            start=WINDOW.start + timedelta(minutes=30), allowed=0, denied=0, require_approval=0
        ),
        DecisionBucket(
            start=WINDOW.start + timedelta(minutes=45), allowed=0, denied=0, require_approval=1
        ),
    )


def test_bucket_totals_match_summary() -> None:
    events = _events(
        *[("allow", WINDOW.start + timedelta(minutes=m)) for m in range(0, 60, 7)],
        *[("deny", WINDOW.start + timedelta(minutes=m)) for m in range(3, 60, 11)],
    )

    buckets = decision_buckets(events, WINDOW, bucket=timedelta(minutes=10))
    summary = summarize_decisions(events, WINDOW)

    assert sum(b.allowed for b in buckets) == summary.allowed
    assert sum(b.denied for b in buckets) == summary.denied


def test_buckets_must_divide_the_window_evenly() -> None:
    with pytest.raises(ValueError, match="bucket"):
        decision_buckets([], WINDOW, bucket=timedelta(minutes=7))


@pytest.mark.parametrize("bucket", [timedelta(0), timedelta(minutes=-5)])
def test_buckets_must_be_positive(bucket: timedelta) -> None:
    with pytest.raises(ValueError, match="bucket"):
        decision_buckets([], WINDOW, bucket=bucket)


# ---------------------------------------------------------------------------
# Deny reason classification
#
# Each reason below is the exact text Ruhusa produces today (core.py and
# delegation.py). If a reason string changes, this table must change with it.
# ---------------------------------------------------------------------------

DENY_REASONS = [
    ("task expired", DenyCategory.TASK_EXPIRED),
    # Delegation chain shape and time bounds
    ("delegation chain does not originate from task initiator", DenyCategory.DELEGATION),
    ("delegation grant g1 is bound to a different task", DenyCategory.DELEGATION),
    ("delegation grant g1 is not active yet", DenyCategory.DELEGATION),
    ("delegation grant g1 has an invalid validity window", DenyCategory.DELEGATION),
    ("delegation grant g1 is expired", DenyCategory.DELEGATION),
    ("delegation chain identity continuity failed", DenyCategory.DELEGATION),
    ("delegated authority exceeds parent scope", DenyCategory.DELEGATION),
    ("request principal is not the final delegatee", DenyCategory.DELEGATION),
    # Invocation provenance (strong and weak mode)
    (
        "invocation id is required when an invocation store is configured",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invocation 'inv-1' not found in trusted store; default deny",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invocation record executor 'agent-2' does not match request principal 'agent-1'",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    ("invocation record is bound to a different task", DenyCategory.INVOCATION_PROVENANCE),
    (
        "invocation record action 'refund' does not match request action 'delete'",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invocation record resource 'a/1' does not match request resource 'a/2'",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invocation record arguments digest does not match request arguments",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    ("invocation record has expired", DenyCategory.INVOCATION_PROVENANCE),
    (
        "authenticated invoker 'gateway' does not match leaf grant grantor 'user-1'",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invoking principal is required for delegated authorization",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    (
        "invoking principal 'agent-9' is not authorised by the delegation chain"
        " (leaf grant grantor is 'user-1')",
        DenyCategory.INVOCATION_PROVENANCE,
    ),
    # Tool identity (strong and weak mode)
    (
        "tool identity is required in the invocation record when a tool registry is"
        " configured; record carries no tool_id",
        DenyCategory.TOOL_IDENTITY,
    ),
    (
        "tool 'refund' implementation 'refund@v1' from invocation record is not in the"
        " trusted registry",
        DenyCategory.TOOL_IDENTITY,
    ),
    (
        "tool 'refund' from invocation record is not authorized to perform action 'delete'",
        DenyCategory.TOOL_IDENTITY,
    ),
    ("tool identity is required when a tool registry is configured", DenyCategory.TOOL_IDENTITY),
    (
        "tool 'refund' implementation 'refund@v1' is not in the trusted registry",
        DenyCategory.TOOL_IDENTITY,
    ),
    ("tool 'refund' is not authorized to perform action 'delete'", DenyCategory.TOOL_IDENTITY),
    # Canonical grants and revocation
    (
        "delegation grant g1 was not issued through a trusted boundary",
        DenyCategory.GRANT_INTEGRITY,
    ),
    ("delegation grant g1 contents do not match the issued grant", DenyCategory.GRANT_INTEGRITY),
    ("delegation grant g1 is revoked", DenyCategory.GRANT_REVOKED),
    # Effective delegated scope
    ("action outside delegated scope", DenyCategory.SCOPE),
    ("resource outside delegated scope", DenyCategory.SCOPE),
    ("arguments exceed delegated scope", DenyCategory.SCOPE),
    # Policy
    ("no policy matched; default deny", DenyCategory.NO_POLICY_MATCHED),
    # Fail-closed dependency failures
    ("invocation store unavailable; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
    ("tool registry unavailable; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
    ("grant issuance status unavailable; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
    ("revocation status unavailable; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
    ("policy evaluation failed; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
    ("audit log unavailable; default deny", DenyCategory.AUDIT_UNAVAILABLE),
]


@pytest.mark.parametrize(("reason", "category"), DENY_REASONS)
def test_every_ruhusa_deny_reason_has_a_category(reason: str, category: DenyCategory) -> None:
    assert classify_deny_reason(reason) is category


@pytest.mark.parametrize(
    "reason",
    ["refunds above 500 are denied by policy", "", "Task Expired"],
)
def test_other_reasons_are_policy_rule_denials(reason: str) -> None:
    assert classify_deny_reason(reason) is DenyCategory.POLICY_RULE


@pytest.mark.parametrize(
    ("reason", "category"),
    [
        # An attacker-chosen invocation id must not make a provenance failure
        # look like a store outage.
        (
            "invocation 'store unavailable; default deny' not found in trusted store; default deny",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        # A fabricated grant id must not move a denial into a different bucket.
        (
            "delegation grant revocation status unavailable; default deny is revoked",
            DenyCategory.GRANT_REVOKED,
        ),
        (
            "delegation grant x is revoked was not issued through a trusted boundary",
            DenyCategory.GRANT_INTEGRITY,
        ),
        (
            "delegation grant no policy matched; default deny is expired",
            DenyCategory.DELEGATION,
        ),
    ],
)
def test_attacker_controlled_identifiers_cannot_change_the_category(
    reason: str, category: DenyCategory
) -> None:
    assert classify_deny_reason(reason) is category


def test_deny_breakdown_counts_only_denials_in_window() -> None:
    at = NOW - timedelta(minutes=5)
    events = [
        _event("deny", at=at, reason="action outside delegated scope", index=0),
        _event("deny", at=at, reason="resource outside delegated scope", index=1),
        _event("deny", at=at, reason="delegation grant g1 is revoked", index=2),
        _event("deny", at=at, reason="no policy matched; default deny", index=3),
        _event("deny", at=at, reason="arguments exceed delegated scope", index=4),
        _event("deny", at=at, reason="no policy matched; default deny", index=5),
        _event("allow", at=at, reason="action outside delegated scope", index=6),
        _event("require_approval", at=at, reason="no policy matched; default deny", index=7),
        _event(
            "deny",
            at=NOW + timedelta(minutes=1),
            reason="delegation grant g1 is revoked",
            index=8,
        ),
    ]

    assert deny_breakdown(events, WINDOW) == (
        DenyCategoryCount(DenyCategory.SCOPE, 3),
        DenyCategoryCount(DenyCategory.NO_POLICY_MATCHED, 2),
        DenyCategoryCount(DenyCategory.GRANT_REVOKED, 1),
    )


def test_deny_breakdown_breaks_ties_by_category_name() -> None:
    at = NOW - timedelta(minutes=5)
    events = [
        _event("deny", at=at, reason="task expired", index=0),
        _event("deny", at=at, reason="action outside delegated scope", index=1),
    ]

    assert deny_breakdown(events, WINDOW) == (
        DenyCategoryCount(DenyCategory.SCOPE, 1),
        DenyCategoryCount(DenyCategory.TASK_EXPIRED, 1),
    )


def test_top_denied_principals_orders_by_count_then_id_and_limits() -> None:
    at = NOW - timedelta(minutes=5)
    events = [
        _event("deny", at=at, principal_id="agent-b", index=0),
        _event("deny", at=at, principal_id="agent-a", index=1),
        _event("deny", at=at, principal_id="agent-c", index=2),
        _event("deny", at=at, principal_id="agent-c", index=3),
        _event("allow", at=at, principal_id="agent-z", index=4),
        _event("allow", at=at, principal_id="agent-z", index=5),
        _event("allow", at=at, principal_id="agent-z", index=6),
    ]

    assert top_denied_principals(events, WINDOW, limit=2) == (
        ("agent-c", 2),
        ("agent-a", 1),
    )


def test_top_denied_principals_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="limit"):
        top_denied_principals([], WINDOW, limit=0)


# ---------------------------------------------------------------------------
# Effective approval state
#
# Stores write EXPIRED lazily, only when a record is touched again. Reporting
# must compute expiry from expires_at instead of trusting the stored state.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", [ApprovalState.PENDING, ApprovalState.APPROVED])
def test_open_approval_past_expiry_is_reported_expired(state: ApprovalState) -> None:
    record = _approval(
        requested_at=NOW - timedelta(hours=2),
        expires_at=NOW - timedelta(minutes=1),
        state=state,
        approved_at=NOW - timedelta(hours=1) if state is ApprovalState.APPROVED else None,
    )

    assert effective_approval_state(record, now=NOW) is ApprovalState.EXPIRED


def test_approval_expires_exactly_at_expires_at() -> None:
    record = _approval(requested_at=NOW - timedelta(hours=1), expires_at=NOW)

    assert effective_approval_state(record, now=NOW) is ApprovalState.EXPIRED
    assert effective_approval_state(record, now=NOW - timedelta(seconds=1)) is (
        ApprovalState.PENDING
    )


@pytest.mark.parametrize(
    "state",
    [ApprovalState.CONSUMED, ApprovalState.REJECTED, ApprovalState.REVOKED],
)
def test_terminal_states_are_not_rewritten_as_expired(state: ApprovalState) -> None:
    record = _approval(
        requested_at=NOW - timedelta(hours=2),
        expires_at=NOW - timedelta(minutes=1),
        state=state,
    )

    assert effective_approval_state(record, now=NOW) is state


# ---------------------------------------------------------------------------
# Approval queue (as of now, independent of the report window)
# ---------------------------------------------------------------------------


def test_queue_counts_only_live_pending_and_unused_approvals() -> None:
    records = [
        _approval(approval_id="p-old", requested_at=NOW - timedelta(minutes=40)),
        _approval(approval_id="p-new", requested_at=NOW - timedelta(minutes=5)),
        _approval(
            approval_id="p-lazily-expired",
            requested_at=NOW - timedelta(hours=3),
            expires_at=NOW - timedelta(hours=1),
        ),
        _approval(
            approval_id="a-unused",
            requested_at=NOW - timedelta(minutes=30),
            state=ApprovalState.APPROVED,
            approved_at=NOW - timedelta(minutes=20),
        ),
        _approval(
            approval_id="c-done",
            requested_at=NOW - timedelta(minutes=30),
            state=ApprovalState.CONSUMED,
            approved_at=NOW - timedelta(minutes=20),
            consumed_at=NOW - timedelta(minutes=10),
        ),
        _approval(
            approval_id="r-done",
            requested_at=NOW - timedelta(minutes=30),
            state=ApprovalState.REJECTED,
            rejected_at=NOW - timedelta(minutes=25),
        ),
    ]

    queue = approval_queue(records, now=NOW)

    assert queue == ApprovalQueue(
        pending=2,
        approved_unused=1,
        oldest_pending_age=timedelta(minutes=40),
        expiring_soon=0,
    )


def test_queue_counts_pending_approvals_expiring_soon() -> None:
    records = [
        _approval(
            approval_id="soon",
            requested_at=NOW - timedelta(minutes=50),
            expires_at=NOW + timedelta(minutes=10),
        ),
        _approval(
            approval_id="boundary",
            requested_at=NOW - timedelta(minutes=50),
            expires_at=NOW + timedelta(minutes=15),
        ),
        _approval(
            approval_id="later",
            requested_at=NOW - timedelta(minutes=50),
            expires_at=NOW + timedelta(minutes=16),
        ),
    ]

    queue = approval_queue(records, now=NOW, expiring_within=timedelta(minutes=15))

    assert queue.pending == 3
    assert queue.expiring_soon == 2


def test_empty_queue_has_no_oldest_age() -> None:
    assert approval_queue([], now=NOW) == ApprovalQueue(
        pending=0,
        approved_unused=0,
        oldest_pending_age=None,
        expiring_soon=0,
    )


# ---------------------------------------------------------------------------
# Approval outcomes (requests made inside the report window)
# ---------------------------------------------------------------------------


def _outcome_records() -> list[ApprovalRecord]:
    t = WINDOW.start
    return [
        # Approved after 2 minutes, then used.
        _approval(
            approval_id="consumed",
            requested_at=t + timedelta(minutes=1),
            state=ApprovalState.CONSUMED,
            approved_at=t + timedelta(minutes=3),
            consumed_at=t + timedelta(minutes=4),
        ),
        # Approved after 4 minutes, still unused.
        _approval(
            approval_id="approved",
            requested_at=t + timedelta(minutes=2),
            state=ApprovalState.APPROVED,
            approved_at=t + timedelta(minutes=6),
        ),
        # Approved after 10 minutes, then revoked: still a human approval.
        _approval(
            approval_id="approved-then-revoked",
            requested_at=t + timedelta(minutes=3),
            state=ApprovalState.REVOKED,
            approved_at=t + timedelta(minutes=13),
            revoked_at=t + timedelta(minutes=20),
        ),
        # Rejected after 6 minutes.
        _approval(
            approval_id="rejected",
            requested_at=t + timedelta(minutes=4),
            state=ApprovalState.REJECTED,
            rejected_at=t + timedelta(minutes=10),
        ),
        # Revoked while pending: never decided by a reviewer.
        _approval(
            approval_id="revoked-pending",
            requested_at=t + timedelta(minutes=5),
            state=ApprovalState.REVOKED,
            revoked_at=t + timedelta(minutes=7),
        ),
        # Stored as pending, but already past expiry.
        _approval(
            approval_id="lazily-expired",
            requested_at=t + timedelta(minutes=6),
            expires_at=t + timedelta(minutes=30),
        ),
        # Still waiting.
        _approval(approval_id="pending", requested_at=t + timedelta(minutes=50)),
        # Outside the window: ignored.
        _approval(
            approval_id="before-window",
            requested_at=t - timedelta(minutes=1),
            state=ApprovalState.REJECTED,
            rejected_at=t + timedelta(minutes=1),
        ),
    ]


def test_outcomes_count_effective_states_for_requests_in_window() -> None:
    outcomes = approval_outcomes(_outcome_records(), WINDOW, now=NOW)

    assert outcomes.requested == 7
    assert outcomes.pending == 1
    assert outcomes.approved_unused == 1
    assert outcomes.consumed == 1
    assert outcomes.rejected == 1
    assert outcomes.revoked == 2
    assert outcomes.expired == 1


def test_human_approved_counts_every_record_a_reviewer_approved() -> None:
    outcomes = approval_outcomes(_outcome_records(), WINDOW, now=NOW)

    assert outcomes.human_approved == 3


def test_approval_rate_is_approved_over_reviewer_decisions() -> None:
    outcomes = approval_outcomes(_outcome_records(), WINDOW, now=NOW)

    assert outcomes.approval_rate == pytest.approx(3 / 4)


def test_time_to_decision_uses_approvals_and_rejections_only() -> None:
    # Decision times in minutes: 2, 4, 10 (approved) and 6 (rejected).
    outcomes = approval_outcomes(_outcome_records(), WINDOW, now=NOW)

    assert outcomes.median_time_to_decision == timedelta(minutes=5)
    assert outcomes.p95_time_to_decision == timedelta(minutes=10)


def test_outcomes_without_reviewer_decisions_have_no_rates() -> None:
    records = [_approval(requested_at=WINDOW.start + timedelta(minutes=1))]

    assert approval_outcomes(records, WINDOW, now=NOW) == ApprovalOutcomes(
        requested=1,
        pending=1,
        approved_unused=0,
        consumed=0,
        rejected=0,
        revoked=0,
        expired=0,
        human_approved=0,
        approval_rate=None,
        median_time_to_decision=None,
        p95_time_to_decision=None,
    )


def test_reporting_does_not_modify_records() -> None:
    record = _approval(
        requested_at=NOW - timedelta(hours=2),
        expires_at=NOW - timedelta(minutes=1),
    )

    approval_queue([record], now=NOW)
    approval_outcomes([record], WINDOW, now=NOW)

    assert record.state is ApprovalState.PENDING
