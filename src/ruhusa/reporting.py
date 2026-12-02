"""Read-only dashboard metrics over audit events and approval records.

Every function here is pure: it reads records and returns new values. Nothing
in this module changes security state, and it does not depend on PostgreSQL.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Protocol, runtime_checkable

from .approvals import ApprovalRecord, ApprovalState
from .audit import AuditEvent
from .models import DecisionEffect


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass(frozen=True)
class ReportWindow:
    """Half-open reporting interval ``[start, end)`` in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("report window bounds must include a timezone")
        start = self.start.astimezone(UTC)
        end = self.end.astimezone(UTC)
        if start >= end:
            raise ValueError("report window start must be before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def contains(self, value: datetime) -> bool:
        return self.start <= _as_utc(value) < self.end


@runtime_checkable
class ReportingSource(Protocol):
    """Read-only access to the records the reporting functions consume."""

    def audit_events(self, window: ReportWindow) -> tuple[AuditEvent, ...]: ...

    def approvals_requested(self, window: ReportWindow) -> tuple[ApprovalRecord, ...]: ...

    def open_approvals(self) -> tuple[ApprovalRecord, ...]: ...


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionSummary:
    allowed: int
    denied: int
    require_approval: int

    @property
    def total(self) -> int:
        return self.allowed + self.denied + self.require_approval

    @property
    def deny_rate(self) -> float | None:
        if self.total == 0:
            return None
        return self.denied / self.total


@dataclass(frozen=True)
class DecisionBucket:
    start: datetime
    allowed: int
    denied: int
    require_approval: int


def _event_time(event: AuditEvent) -> datetime:
    return _as_utc(datetime.fromisoformat(event.timestamp))


def _event_effect(event: AuditEvent) -> DecisionEffect:
    try:
        return DecisionEffect(event.effect)
    except ValueError:
        raise ValueError(f"unknown audit effect {event.effect!r}") from None


def _events_in(events: Iterable[AuditEvent], window: ReportWindow) -> Iterator[AuditEvent]:
    for event in events:
        if window.contains(_event_time(event)):
            yield event


def _count_effects(events: Iterable[AuditEvent]) -> Counter[DecisionEffect]:
    return Counter(_event_effect(event) for event in events)


def summarize_decisions(events: Iterable[AuditEvent], window: ReportWindow) -> DecisionSummary:
    counts = _count_effects(_events_in(events, window))
    return DecisionSummary(
        allowed=counts[DecisionEffect.ALLOW],
        denied=counts[DecisionEffect.DENY],
        require_approval=counts[DecisionEffect.REQUIRE_APPROVAL],
    )


def decision_buckets(
    events: Iterable[AuditEvent], window: ReportWindow, *, bucket: timedelta
) -> tuple[DecisionBucket, ...]:
    if bucket <= timedelta(0):
        raise ValueError("bucket size must be positive")
    span = window.end - window.start
    if span % bucket:
        raise ValueError("bucket size must divide the report window evenly")

    bucket_count = span // bucket
    counts: list[Counter[DecisionEffect]] = [Counter() for _ in range(bucket_count)]
    for event in _events_in(events, window):
        index = (_event_time(event) - window.start) // bucket
        counts[index][_event_effect(event)] += 1

    return tuple(
        DecisionBucket(
            start=window.start + bucket * index,
            allowed=count[DecisionEffect.ALLOW],
            denied=count[DecisionEffect.DENY],
            require_approval=count[DecisionEffect.REQUIRE_APPROVAL],
        )
        for index, count in enumerate(counts)
    )


# ---------------------------------------------------------------------------
# Deny reasons
# ---------------------------------------------------------------------------


class DenyCategory(str, Enum):
    TASK_EXPIRED = "task_expired"
    DELEGATION = "delegation"
    INVOCATION_PROVENANCE = "invocation_provenance"
    TOOL_IDENTITY = "tool_identity"
    GRANT_INTEGRITY = "grant_integrity"
    GRANT_REVOKED = "grant_revoked"
    SCOPE = "scope"
    NO_POLICY_MATCHED = "no_policy_matched"
    POLICY_RULE = "policy_rule"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    AUDIT_UNAVAILABLE = "audit_unavailable"


@dataclass(frozen=True)
class DenyCategoryCount:
    category: DenyCategory
    count: int


# Reasons embed caller-controlled identifiers (grant, invocation, tool, and
# principal ids). Each pattern must match the whole reason so an identifier
# containing another reason's text cannot move a denial into that category.
_DENY_REASON_PATTERNS: tuple[tuple[re.Pattern[str], DenyCategory], ...] = tuple(
    (re.compile(pattern, re.DOTALL), category)
    for pattern, category in (
        (r"task expired", DenyCategory.TASK_EXPIRED),
        (r"delegation chain does not originate from task initiator", DenyCategory.DELEGATION),
        (r"delegation grant .+ is bound to a different task", DenyCategory.DELEGATION),
        (r"delegation grant .+ is not active yet", DenyCategory.DELEGATION),
        (r"delegation grant .+ has an invalid validity window", DenyCategory.DELEGATION),
        (r"delegation grant .+ is expired", DenyCategory.DELEGATION),
        (r"delegation chain identity continuity failed", DenyCategory.DELEGATION),
        (r"delegated authority exceeds parent scope", DenyCategory.DELEGATION),
        (r"request principal is not the final delegatee", DenyCategory.DELEGATION),
        (
            r"invocation id is required when an invocation store is configured",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"invocation .+ not found in trusted store; default deny",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"invocation record executor .+ does not match request principal .+",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (r"invocation record is bound to a different task", DenyCategory.INVOCATION_PROVENANCE),
        (
            r"invocation record (action|resource) .+ does not match request (action|resource) .+",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"invocation record arguments digest does not match request arguments",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (r"invocation record has expired", DenyCategory.INVOCATION_PROVENANCE),
        (
            r"authenticated invoker .+ does not match leaf grant grantor .+",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"invoking principal is required for delegated authorization",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"invoking principal .+ is not authorised by the delegation chain"
            r" \(leaf grant grantor is .+\)",
            DenyCategory.INVOCATION_PROVENANCE,
        ),
        (
            r"tool identity is required in the invocation record when a tool registry is"
            r" configured; record carries no tool_id",
            DenyCategory.TOOL_IDENTITY,
        ),
        (
            r"tool identity is required when a tool registry is configured",
            DenyCategory.TOOL_IDENTITY,
        ),
        (r"tool .+ is not in the trusted registry", DenyCategory.TOOL_IDENTITY),
        (r"tool .+ is not authorized to perform action .+", DenyCategory.TOOL_IDENTITY),
        (
            r"delegation grant .+ was not issued through a trusted boundary",
            DenyCategory.GRANT_INTEGRITY,
        ),
        (
            r"delegation grant .+ contents do not match the issued grant",
            DenyCategory.GRANT_INTEGRITY,
        ),
        (r"delegation grant .+ is revoked", DenyCategory.GRANT_REVOKED),
        (r"(action|resource) outside delegated scope", DenyCategory.SCOPE),
        (r"arguments exceed delegated scope", DenyCategory.SCOPE),
        (r"no policy matched; default deny", DenyCategory.NO_POLICY_MATCHED),
        (
            r"(invocation store|tool registry|grant issuance status|revocation status)"
            r" unavailable; default deny",
            DenyCategory.DEPENDENCY_UNAVAILABLE,
        ),
        (r"policy evaluation failed; default deny", DenyCategory.DEPENDENCY_UNAVAILABLE),
        (r"audit log unavailable; default deny", DenyCategory.AUDIT_UNAVAILABLE),
    )
)


def classify_deny_reason(reason: str) -> DenyCategory:
    """Map a Ruhusa deny reason to a category; anything else is a policy rule."""
    for pattern, category in _DENY_REASON_PATTERNS:
        if pattern.fullmatch(reason):
            return category
    return DenyCategory.POLICY_RULE


def _denials_in(events: Iterable[AuditEvent], window: ReportWindow) -> Iterator[AuditEvent]:
    for event in _events_in(events, window):
        if _event_effect(event) is DecisionEffect.DENY:
            yield event


def deny_breakdown(
    events: Iterable[AuditEvent], window: ReportWindow
) -> tuple[DenyCategoryCount, ...]:
    counts = Counter(classify_deny_reason(event.reason) for event in _denials_in(events, window))
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].value))
    return tuple(DenyCategoryCount(category, count) for category, count in ordered)


def top_denied_principals(
    events: Iterable[AuditEvent], window: ReportWindow, *, limit: int = 10
) -> tuple[tuple[str, int], ...]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    counts = Counter(event.principal_id for event in _denials_in(events, window))
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return tuple(ordered[:limit])


# ---------------------------------------------------------------------------
# Human approvals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalQueue:
    pending: int
    approved_unused: int
    oldest_pending_age: timedelta | None
    expiring_soon: int


@dataclass(frozen=True)
class ApprovalOutcomes:
    requested: int
    pending: int
    approved_unused: int
    consumed: int
    rejected: int
    revoked: int
    expired: int
    human_approved: int
    approval_rate: float | None
    median_time_to_decision: timedelta | None
    p95_time_to_decision: timedelta | None


def effective_approval_state(record: ApprovalRecord, *, now: datetime) -> ApprovalState:
    """Return the state a store would report if the record were touched at ``now``.

    Stores persist EXPIRED lazily, so a stored PENDING or APPROVED record may
    already be past its expiry.
    """
    if record.state in {ApprovalState.PENDING, ApprovalState.APPROVED} and _as_utc(now) >= _as_utc(
        record.expires_at
    ):
        return ApprovalState.EXPIRED
    return record.state


def approval_queue(
    records: Iterable[ApprovalRecord],
    *,
    now: datetime,
    expiring_within: timedelta = timedelta(minutes=15),
) -> ApprovalQueue:
    observed_at = _as_utc(now)
    pending: list[ApprovalRecord] = []
    approved_unused = 0
    for record in records:
        state = effective_approval_state(record, now=observed_at)
        if state is ApprovalState.PENDING:
            pending.append(record)
        elif state is ApprovalState.APPROVED:
            approved_unused += 1

    oldest = min((_as_utc(r.requested_at) for r in pending), default=None)
    expiring_soon = sum(
        1 for r in pending if _as_utc(r.expires_at) - observed_at <= expiring_within
    )
    return ApprovalQueue(
        pending=len(pending),
        approved_unused=approved_unused,
        oldest_pending_age=None if oldest is None else observed_at - oldest,
        expiring_soon=expiring_soon,
    )


def _nearest_rank(sorted_values: list[timedelta], percentile: float) -> timedelta:
    rank = math.ceil(percentile * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def approval_outcomes(
    records: Iterable[ApprovalRecord], window: ReportWindow, *, now: datetime
) -> ApprovalOutcomes:
    in_window = [r for r in records if window.contains(r.requested_at)]
    states = Counter(effective_approval_state(r, now=now) for r in in_window)

    human_approved = sum(1 for r in in_window if r.approved_at is not None)
    rejected = sum(1 for r in in_window if r.rejected_at is not None)
    reviewer_decisions = human_approved + rejected

    decision_times = sorted(
        _as_utc(decided_at) - _as_utc(r.requested_at)
        for r in in_window
        if (decided_at := r.approved_at or r.rejected_at) is not None
    )

    return ApprovalOutcomes(
        requested=len(in_window),
        pending=states[ApprovalState.PENDING],
        approved_unused=states[ApprovalState.APPROVED],
        consumed=states[ApprovalState.CONSUMED],
        rejected=states[ApprovalState.REJECTED],
        revoked=states[ApprovalState.REVOKED],
        expired=states[ApprovalState.EXPIRED],
        human_approved=human_approved,
        approval_rate=None if reviewer_decisions == 0 else human_approved / reviewer_decisions,
        median_time_to_decision=statistics.median(decision_times) if decision_times else None,
        p95_time_to_decision=_nearest_rank(decision_times, 0.95) if decision_times else None,
    )
