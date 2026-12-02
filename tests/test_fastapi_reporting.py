"""Read-only dashboard API and page over ``ruhusa.reporting``.

The router exposes aggregated decision, denial, and approval metrics plus an
HTML page that renders them. It must require host-supplied authorization,
accept only GET, never return raw deny reasons or arguments, and never leak
backend error details. The page must load nothing from outside the client's
own deployment.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402

from ruhusa.approvals import ApprovalRecord, ApprovalState  # noqa: E402
from ruhusa.audit import AuditEvent  # noqa: E402
from ruhusa.integrations.fastapi_reporting import create_reporting_router  # noqa: E402
from ruhusa.reporting import ReportingSource, ReportWindow  # noqa: E402

NOW = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)
ENDPOINTS = ["/summary", "/decisions", "/denials", "/approvals"]
SECRET_REASON = "refunds for account 4111-1111 are blocked by policy"


def _event(effect: str, *, minutes_ago: int, reason: str, principal_id: str, i: int) -> AuditEvent:
    return AuditEvent(
        audit_id=f"audit-{i}",
        timestamp=(NOW - timedelta(minutes=minutes_ago)).isoformat(),
        principal_id=principal_id,
        task_id="task-1",
        action="refund",
        resource="account/4111-1111",
        arguments={"amount": 999},
        effect=effect,
        reason=reason,
        policy_id="policy-1",
        previous_hash="GENESIS",
        event_hash=f"hash-{i}",
    )


def _events() -> list[AuditEvent]:
    specs = [
        ("allow", 10, "allowed by policy", "agent-1"),
        ("allow", 20, "allowed by policy", "agent-1"),
        ("allow", 70, "allowed by policy", "agent-2"),
        ("deny", 15, "action outside delegated scope", "agent-2"),
        ("deny", 25, "no policy matched; default deny", "agent-2"),
        ("deny", 30, SECRET_REASON, "agent-3"),
        ("require_approval", 5, "refund needs review", "agent-1"),
        # Older than the default 24-hour window.
        ("deny", 60 * 30, "task expired", "agent-9"),
    ]
    return [
        _event(effect, minutes_ago=m, reason=reason, principal_id=principal, i=i)
        for i, (effect, m, reason, principal) in enumerate(specs)
    ]


def _approvals() -> list[ApprovalRecord]:
    def record(approval_id: str, minutes_ago: int, **kwargs: Any) -> ApprovalRecord:
        requested_at = NOW - timedelta(minutes=minutes_ago)
        return ApprovalRecord(
            approval_id=approval_id,
            invocation_id=f"inv-{approval_id}",
            task_id="task-1",
            requested_at=requested_at,
            expires_at=kwargs.pop("expires_at", requested_at + timedelta(hours=2)),
            **kwargs,
        )

    return [
        record("pending", 30),
        record(
            "approved",
            40,
            state=ApprovalState.APPROVED,
            approved_by="human:reviewer",
            approved_at=NOW - timedelta(minutes=38),
        ),
        record(
            "rejected",
            50,
            state=ApprovalState.REJECTED,
            rejected_by="human:reviewer",
            rejected_at=NOW - timedelta(minutes=46),
        ),
        # Stored as pending but already past expiry.
        record("stale", 200, expires_at=NOW - timedelta(minutes=1)),
    ]


class FakeSource:
    def __init__(self) -> None:
        self.events = _events()
        self.approvals = _approvals()
        self.calls: list[tuple[str, ReportWindow | None]] = []

    def audit_events(self, window: ReportWindow) -> tuple[AuditEvent, ...]:
        self.calls.append(("audit_events", window))
        return tuple(self.events)

    def approvals_requested(self, window: ReportWindow) -> tuple[ApprovalRecord, ...]:
        self.calls.append(("approvals_requested", window))
        return tuple(self.approvals)

    def open_approvals(self) -> tuple[ApprovalRecord, ...]:
        self.calls.append(("open_approvals", None))
        return tuple(
            r for r in self.approvals if r.state in {ApprovalState.PENDING, ApprovalState.APPROVED}
        )


class BrokenSource(FakeSource):
    def audit_events(self, window: ReportWindow) -> tuple[AuditEvent, ...]:
        raise RuntimeError("connection to postgresql://admin:hunter2@db failed")

    def approvals_requested(self, window: ReportWindow) -> tuple[ApprovalRecord, ...]:
        raise RuntimeError("connection to postgresql://admin:hunter2@db failed")

    def open_approvals(self) -> tuple[ApprovalRecord, ...]:
        raise RuntimeError("connection to postgresql://admin:hunter2@db failed")


def _require_viewer(request: Request) -> None:
    if request.headers.get("x-test-viewer") != "security-engineer":
        raise HTTPException(status_code=403, detail="forbidden")


def _app(source: ReportingSource, *, prefix: str = "/reporting", **kwargs: Any) -> FastAPI:
    app = FastAPI()
    app.include_router(
        create_reporting_router(source, authorize=_require_viewer, clock=lambda: NOW, **kwargs),
        prefix=prefix,
    )
    return app


class Response:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body)


async def _call(
    app: FastAPI,
    path: str,
    *,
    method: str = "GET",
    params: dict[str, str] | None = None,
    viewer: bool = True,
    prefix: str = "/reporting",
) -> Response:
    headers = [(b"host", b"testserver")]
    if viewer:
        headers.append((b"x-test-viewer", b"security-engineer"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": prefix + path,
        "raw_path": (prefix + path).encode(),
        "root_path": "",
        "query_string": urlencode(params or {}).encode(),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    response_headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return Response(start["status"], response_headers, body)


# ---------------------------------------------------------------------------
# Access control and method restrictions
# ---------------------------------------------------------------------------


def test_router_cannot_be_built_without_authorization() -> None:
    with pytest.raises(TypeError):
        create_reporting_router(FakeSource())  # type: ignore[call-arg]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_unauthorized_requests_are_rejected_before_reading(path: str) -> None:
    source = FakeSource()

    response = await _call(_app(source), path, viewer=False)

    assert response.status == 403
    assert source.calls == []


@pytest.mark.asyncio
async def test_authorization_runs_before_parameter_validation() -> None:
    response = await _call(
        _app(FakeSource()), "/summary", params={"start": "not-a-date"}, viewer=False
    )

    assert response.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_write_methods_are_not_allowed(path: str, method: str) -> None:
    source = FakeSource()

    response = await _call(_app(source), path, method=method)

    assert response.status == 405
    assert source.calls == []


def test_router_only_declares_get_routes() -> None:
    router = create_reporting_router(FakeSource(), authorize=_require_viewer)

    for route in router.routes:
        assert route.methods <= {"GET", "HEAD"}  # type: ignore[attr-defined]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_responses_are_not_cacheable(path: str) -> None:
    response = await _call(_app(FakeSource()), path)

    assert response.status == 200
    assert response.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------------------
# Report window parameters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_window_is_the_last_24_hours() -> None:
    source = FakeSource()

    body = (await _call(_app(source), "/summary")).json()

    assert body["window"] == {
        "start": (NOW - timedelta(hours=24)).isoformat(),
        "end": NOW.isoformat(),
    }
    assert ("audit_events", ReportWindow(NOW - timedelta(hours=24), NOW)) in source.calls


@pytest.mark.asyncio
async def test_explicit_window_is_used() -> None:
    source = FakeSource()
    start = NOW - timedelta(hours=1)

    body = (
        await _call(
            _app(source),
            "/summary",
            params={"start": start.isoformat(), "end": NOW.isoformat()},
        )
    ).json()

    assert body["window"] == {"start": start.isoformat(), "end": NOW.isoformat()}
    assert body["decisions"]["allowed"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"start": "2026-11-23T11:00:00", "end": "2026-11-23T12:00:00"},
        {"start": "2026-11-23T12:00:00+00:00", "end": "2026-11-23T11:00:00+00:00"},
        {"start": "not-a-date"},
    ],
    ids=["naive", "reversed", "malformed"],
)
async def test_invalid_windows_are_rejected(params: dict[str, str]) -> None:
    source = FakeSource()

    response = await _call(_app(source), "/summary", params=params)

    assert response.status == 422
    assert source.calls == []


@pytest.mark.asyncio
async def test_windows_longer_than_the_maximum_are_rejected() -> None:
    source = FakeSource()
    params = {"start": (NOW - timedelta(days=8)).isoformat(), "end": NOW.isoformat()}

    response = await _call(_app(source, max_window=timedelta(days=7)), "/summary", params=params)

    assert response.status == 422
    assert source.calls == []


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summary_reports_decisions_queue_and_human_approvals() -> None:
    body = (await _call(_app(FakeSource()), "/summary")).json()

    assert body["decisions"] == {
        "allowed": 3,
        "denied": 3,
        "require_approval": 1,
        "total": 7,
        "deny_rate": pytest.approx(3 / 7),
    }
    assert body["approval_queue"] == {
        "pending": 1,
        "approved_unused": 1,
        "oldest_pending_age_seconds": 30 * 60.0,
        "expiring_soon": 0,
    }
    assert body["human_approved"] == 1


@pytest.mark.asyncio
async def test_decisions_returns_zero_filled_buckets() -> None:
    params = {
        "start": (NOW - timedelta(hours=2)).isoformat(),
        "end": NOW.isoformat(),
        "bucket_seconds": "3600",
    }

    body = (await _call(_app(FakeSource()), "/decisions", params=params)).json()

    assert body["bucket_seconds"] == 3600
    assert body["buckets"] == [
        {
            "start": (NOW - timedelta(hours=2)).isoformat(),
            "allowed": 1,
            "denied": 0,
            "require_approval": 0,
        },
        {
            "start": (NOW - timedelta(hours=1)).isoformat(),
            "allowed": 2,
            "denied": 3,
            "require_approval": 1,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bucket_seconds",
    ["0", "-60", "7"],
    ids=["zero", "negative", "uneven"],
)
async def test_invalid_buckets_are_rejected(bucket_seconds: str) -> None:
    response = await _call(
        _app(FakeSource()), "/decisions", params={"bucket_seconds": bucket_seconds}
    )

    assert response.status == 422


@pytest.mark.asyncio
async def test_too_many_buckets_are_rejected() -> None:
    response = await _call(_app(FakeSource()), "/decisions", params={"bucket_seconds": "60"})

    assert response.status == 422


@pytest.mark.asyncio
async def test_denials_report_categories_and_top_principals() -> None:
    body = (await _call(_app(FakeSource()), "/denials", params={"limit": "1"})).json()

    assert body["categories"] == [
        {"category": "no_policy_matched", "count": 1},
        {"category": "policy_rule", "count": 1},
        {"category": "scope", "count": 1},
    ]
    assert body["top_principals"] == [{"principal_id": "agent-2", "count": 2}]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["0", "101"])
async def test_denials_limit_is_bounded(limit: str) -> None:
    response = await _call(_app(FakeSource()), "/denials", params={"limit": limit})

    assert response.status == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_raw_reasons_resources_and_arguments_are_never_returned(path: str) -> None:
    response = await _call(_app(FakeSource()), path)

    text = response.body.decode()
    assert SECRET_REASON not in text
    assert "4111-1111" not in text
    assert "999" not in text


@pytest.mark.asyncio
async def test_approvals_report_queue_and_outcomes() -> None:
    body = (await _call(_app(FakeSource()), "/approvals")).json()

    assert body["queue"] == {
        "pending": 1,
        "approved_unused": 1,
        "oldest_pending_age_seconds": 30 * 60.0,
        "expiring_soon": 0,
    }
    assert body["outcomes"] == {
        "requested": 4,
        "pending": 1,
        "approved_unused": 1,
        "consumed": 0,
        "rejected": 1,
        "revoked": 0,
        "expired": 1,
        "human_approved": 1,
        "approval_rate": 0.5,
        "median_time_to_decision_seconds": 180.0,
        "p95_time_to_decision_seconds": 240.0,
    }


@pytest.mark.asyncio
async def test_expiring_soon_threshold_is_configurable() -> None:
    body = (
        await _call(
            _app(FakeSource()),
            "/approvals",
            params={"expiring_within_seconds": str(2 * 60 * 60)},
        )
    ).json()

    assert body["queue"]["expiring_soon"] == 1


# ---------------------------------------------------------------------------
# Backend failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ENDPOINTS)
async def test_source_failures_return_503_without_details(path: str) -> None:
    response = await _call(_app(BrokenSource()), path)

    assert response.status == 503
    assert response.json() == {"detail": "reporting source unavailable"}
    assert "hunter2" not in response.body.decode()


# ---------------------------------------------------------------------------
# Dashboard page
#
# The page is static: it embeds no metrics and fetches the JSON endpoints from
# the browser. Clients self-host it, often on locked-down networks, so it must
# be self-contained and run under a strict Content-Security-Policy.
# ---------------------------------------------------------------------------

PAGE = "/"
SVG_NAMESPACE = "http://www.w3.org/2000/svg"


async def _page(**kwargs: Any) -> Response:
    response = await _call(_app(FakeSource()), PAGE, **kwargs)
    assert response.status == 200
    return response


def _blocks(html: str, tag: str) -> list[str]:
    return re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", html, flags=re.DOTALL | re.IGNORECASE)


def _script(html: str) -> str:
    (script,) = _blocks(html, "script")
    return script


def _markup(html: str) -> str:
    """The page with its script and style bodies removed."""
    without_script = re.sub(r"<script\b.*?</script>", "", html, flags=re.DOTALL)
    return re.sub(r"<style\b.*?</style>", "", without_script, flags=re.DOTALL)


def _csp(response: Response) -> dict[str, list[str]]:
    directives: dict[str, list[str]] = {}
    for directive in response.headers["content-security-policy"].split(";"):
        name, *values = directive.split()
        directives[name] = values
    return directives


def _sha256(source: str) -> str:
    digest = hashlib.sha256(source.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode()}'"


@pytest.mark.asyncio
async def test_page_requires_authorization() -> None:
    source = FakeSource()

    response = await _call(_app(source), PAGE, viewer=False)

    assert response.status == 403
    assert source.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_page_rejects_write_methods(method: str) -> None:
    response = await _call(_app(FakeSource()), PAGE, method=method)

    assert response.status == 405


@pytest.mark.asyncio
async def test_page_is_utf8_html() -> None:
    response = await _page()

    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.body.decode().lstrip().lower().startswith("<!doctype html>")


@pytest.mark.asyncio
async def test_page_embeds_no_report_data() -> None:
    source = FakeSource()

    response = await _call(_app(source), PAGE)

    assert response.status == 200
    assert source.calls == []


@pytest.mark.asyncio
async def test_page_is_served_with_security_headers() -> None:
    headers = (await _page()).headers

    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"


@pytest.mark.asyncio
async def test_csp_only_allows_calls_back_to_the_same_deployment() -> None:
    csp = _csp(await _page())

    assert csp["default-src"] == ["'none'"]
    assert csp["connect-src"] == ["'self'"]
    assert csp["frame-ancestors"] == ["'none'"]
    assert csp["base-uri"] == ["'none'"]
    assert csp["form-action"] == ["'none'"]
    for values in csp.values():
        for value in values:
            assert value not in {"*", "'unsafe-inline'", "'unsafe-eval'", "'unsafe-hashes'"}
            assert not value.startswith(("http:", "https:", "data:", "blob:"))


@pytest.mark.asyncio
async def test_csp_allows_exactly_the_page_script_and_style() -> None:
    response = await _page()
    html = response.body.decode()
    csp = _csp(response)

    (style,) = _blocks(html, "style")
    assert csp["script-src"] == [_sha256(_script(html))]
    assert csp["style-src"] == [_sha256(style)]


@pytest.mark.asyncio
async def test_page_loads_nothing_from_outside() -> None:
    html = (await _page()).body.decode()

    urls = set(re.findall(r"[a-z][a-z0-9+.-]*://[^\s\"'<>)]+", html, flags=re.IGNORECASE))
    assert urls <= {SVG_NAMESPACE}
    assert re.search(r"\b(src|href|action)\s*=", _markup(html), flags=re.IGNORECASE) is None
    assert "@import" not in html and "url(" not in html


@pytest.mark.asyncio
async def test_page_has_no_inline_style_or_event_handler_attributes() -> None:
    markup = _markup((await _page()).body.decode())

    assert re.search(r"\sstyle\s*=", markup, flags=re.IGNORECASE) is None
    assert re.search(r"\son[a-z]+\s*=", markup, flags=re.IGNORECASE) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sink",
    [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        'setTimeout("',
        'setAttribute("style"',
        'setAttribute("on',
        "createContextualFragment",
        "DOMParser",
    ],
)
async def test_script_never_turns_data_into_markup_or_code(sink: str) -> None:
    # Principal ids and other values come from agents, so they must only ever
    # reach the page as text.
    assert sink not in _script((await _page()).body.decode())


@pytest.mark.asyncio
async def test_script_calls_the_api_with_relative_paths() -> None:
    script = _script((await _page()).body.decode())

    for endpoint in ("summary", "decisions", "denials", "approvals"):
        assert f'"{endpoint}"' in script
    assert re.search(r"[\"'`]/(summary|decisions|denials|approvals)", script) is None
    assert 'credentials: "same-origin"' in script


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["/reporting", "/client/security/ruhusa", ""])
async def test_page_works_under_any_mount_prefix(prefix: str) -> None:
    response = await _call(_app(FakeSource(), prefix=prefix), PAGE, prefix=prefix)

    assert response.status == 200
    assert response.headers["content-type"].startswith("text/html")


@pytest.mark.asyncio
async def test_page_states_what_the_numbers_do_not_cover() -> None:
    text = _markup((await _page()).body.decode())

    assert "not verified by Ruhusa" in text
    assert "audit log could not be written" in text
