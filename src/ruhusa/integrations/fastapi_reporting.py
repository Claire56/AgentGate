from __future__ import annotations

import base64
import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import cache
from importlib.resources import files
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

from ..reporting import (
    ApprovalOutcomes,
    ApprovalQueue,
    DecisionSummary,
    ReportingSource,
    ReportWindow,
    approval_outcomes,
    approval_queue,
    decision_buckets,
    deny_breakdown,
    summarize_decisions,
    top_denied_principals,
)

MAX_BUCKETS = 1000
_UNAVAILABLE = "reporting source unavailable"
_NO_STORE = {"Cache-Control": "no-store"}
_PAGE_RESOURCE = "fastapi_reporting_page.html"


def _csp_hash(source: str) -> str:
    digest = hashlib.sha256(source.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode()}'"


def _only_block(html: str, tag: str) -> str:
    blocks = re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", html, flags=re.DOTALL | re.IGNORECASE)
    if len(blocks) != 1:
        raise RuntimeError(f"dashboard page must contain exactly one <{tag}> block")
    return blocks[0]


@cache
def _dashboard_page() -> tuple[str, dict[str, str]]:
    html = files(__package__).joinpath(_PAGE_RESOURCE).read_text(encoding="utf-8")
    # Hash-based CSP: the browser runs only this exact script and style, and the
    # page may contact nothing but the deployment that served it.
    csp = "; ".join(
        (
            "default-src 'none'",
            f"script-src {_csp_hash(_only_block(html, 'script'))}",
            f"style-src {_csp_hash(_only_block(html, 'style'))}",
            "connect-src 'self'",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
        )
    )
    headers = {
        **_NO_STORE,
        "Content-Security-Policy": csp,
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }
    return html, headers


def _seconds(value: timedelta | None) -> float | None:
    return None if value is None else value.total_seconds()


def _window_json(window: ReportWindow) -> dict[str, str]:
    return {"start": window.start.isoformat(), "end": window.end.isoformat()}


def _decisions_json(summary: DecisionSummary) -> dict[str, Any]:
    return {
        "allowed": summary.allowed,
        "denied": summary.denied,
        "require_approval": summary.require_approval,
        "total": summary.total,
        "deny_rate": summary.deny_rate,
    }


def _queue_json(queue: ApprovalQueue) -> dict[str, Any]:
    return {
        "pending": queue.pending,
        "approved_unused": queue.approved_unused,
        "oldest_pending_age_seconds": _seconds(queue.oldest_pending_age),
        "expiring_soon": queue.expiring_soon,
    }


def _outcomes_json(outcomes: ApprovalOutcomes) -> dict[str, Any]:
    return {
        "requested": outcomes.requested,
        "pending": outcomes.pending,
        "approved_unused": outcomes.approved_unused,
        "consumed": outcomes.consumed,
        "rejected": outcomes.rejected,
        "revoked": outcomes.revoked,
        "expired": outcomes.expired,
        "human_approved": outcomes.human_approved,
        "approval_rate": outcomes.approval_rate,
        "median_time_to_decision_seconds": _seconds(outcomes.median_time_to_decision),
        "p95_time_to_decision_seconds": _seconds(outcomes.p95_time_to_decision),
    }


def _respond(compute: Callable[[], dict[str, Any]]) -> JSONResponse:
    try:
        content = compute()
    except Exception:
        # Backend errors can carry DSNs or credentials; never echo them.
        raise HTTPException(status_code=503, detail=_UNAVAILABLE) from None
    return JSONResponse(content, headers=_NO_STORE)


def create_reporting_router(
    source: ReportingSource,
    *,
    authorize: Callable[..., Any],
    clock: Callable[[], datetime] | None = None,
    default_window: timedelta = timedelta(hours=24),
    max_window: timedelta = timedelta(days=31),
) -> APIRouter:
    """Build a read-only dashboard router over a reporting source.

    ``authorize`` is a FastAPI dependency supplied by the host. It must
    authenticate the caller and raise ``HTTPException`` for anyone who may not
    view security metrics; it runs before any query parameter is processed.

    Responses contain only aggregates, deny categories, and principal ids.
    Raw deny reasons, resources, and arguments are never returned.

    ``GET /`` serves a self-contained dashboard page that reads the JSON
    endpoints relative to its own URL, so it works under any mount prefix.
    """
    if max_window <= timedelta(0):
        raise ValueError("max_window must be positive")
    if not timedelta(0) < default_window <= max_window:
        raise ValueError("default_window must be positive and within max_window")

    now = clock or (lambda: datetime.now(UTC))
    router = APIRouter(dependencies=[Depends(authorize)])

    def report_window(
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> ReportWindow:
        end = end or now()
        start = start or end - default_window
        try:
            window = ReportWindow(start=start, end=end)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if window.end - window.start > max_window:
            raise HTTPException(status_code=422, detail="report window exceeds the maximum")
        return window

    @router.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        html, headers = _dashboard_page()
        return HTMLResponse(html, headers=headers)

    @router.get("/summary")
    def summary(window: ReportWindow = Depends(report_window)) -> JSONResponse:
        def compute() -> dict[str, Any]:
            observed_at = now()
            outcomes = approval_outcomes(
                source.approvals_requested(window), window, now=observed_at
            )
            return {
                "window": _window_json(window),
                "decisions": _decisions_json(
                    summarize_decisions(source.audit_events(window), window)
                ),
                "approval_queue": _queue_json(
                    approval_queue(source.open_approvals(), now=observed_at)
                ),
                "human_approved": outcomes.human_approved,
            }

        return _respond(compute)

    @router.get("/decisions")
    def decisions(
        window: ReportWindow = Depends(report_window),
        bucket_seconds: int = Query(3600, gt=0),
    ) -> JSONResponse:
        bucket = timedelta(seconds=bucket_seconds)
        span = window.end - window.start
        if span % bucket:
            raise HTTPException(
                status_code=422, detail="bucket size must divide the report window evenly"
            )
        if span // bucket > MAX_BUCKETS:
            raise HTTPException(
                status_code=422, detail=f"report window would exceed {MAX_BUCKETS} buckets"
            )

        def compute() -> dict[str, Any]:
            buckets = decision_buckets(source.audit_events(window), window, bucket=bucket)
            return {
                "window": _window_json(window),
                "bucket_seconds": bucket_seconds,
                "buckets": [
                    {
                        "start": b.start.isoformat(),
                        "allowed": b.allowed,
                        "denied": b.denied,
                        "require_approval": b.require_approval,
                    }
                    for b in buckets
                ],
            }

        return _respond(compute)

    @router.get("/denials")
    def denials(
        window: ReportWindow = Depends(report_window),
        limit: int = Query(10, ge=1, le=100),
    ) -> JSONResponse:
        def compute() -> dict[str, Any]:
            events = source.audit_events(window)
            return {
                "window": _window_json(window),
                "categories": [
                    {"category": c.category.value, "count": c.count}
                    for c in deny_breakdown(events, window)
                ],
                "top_principals": [
                    {"principal_id": principal_id, "count": count}
                    for principal_id, count in top_denied_principals(events, window, limit=limit)
                ],
            }

        return _respond(compute)

    @router.get("/approvals")
    def approvals(
        window: ReportWindow = Depends(report_window),
        expiring_within_seconds: int = Query(15 * 60, ge=0, le=7 * 24 * 60 * 60),
    ) -> JSONResponse:
        def compute() -> dict[str, Any]:
            observed_at = now()
            queue = approval_queue(
                source.open_approvals(),
                now=observed_at,
                expiring_within=timedelta(seconds=expiring_within_seconds),
            )
            outcomes = approval_outcomes(
                source.approvals_requested(window), window, now=observed_at
            )
            return {
                "window": _window_json(window),
                "queue": _queue_json(queue),
                "outcomes": _outcomes_json(outcomes),
            }

        return _respond(compute)

    return router
