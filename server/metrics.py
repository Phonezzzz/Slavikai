"""Bounded in-process metrics contract for Interaction surfaces (E08).

Counters only, over the same stable machine codes as /healthz,
diagnostics and the structured log contract. The registry is closed:
every metric name and every label value is registered up front, so
cardinality is bounded by construction and no principal, run or
session identifier can become a label. An unregistered metric, label
or value is a programmer error at the call site and raises, mirroring
``server.observability.log_event``.

Scope is the process: counters start at zero when the process starts
and reset on restart. There is no persistence and no cross-process
aggregation; the snapshot says so explicitly (``scope``/``reset``/
``started_at``) instead of implying durable totals. A series that has
never fired is reported as ``0``, not omitted, so absence is never
ambiguous with "unknown".

Reasons are events, not a mutually exclusive request classification:
a rejected Cloudflare assertion increments both
``auth_denials_total{reason="assertion_rejected"}`` and the resulting
``auth_denials_total{reason="unauthorized"}``.
"""

from __future__ import annotations

import itertools
import threading
from datetime import UTC, datetime

from shared.models import JSONValue

# metric name -> label name -> closed set of allowed values.
METRIC_DEFINITIONS: dict[str, dict[str, frozenset[str]]] = {
    "auth_denials_total": {
        "reason": frozenset(
            {
                "unauthorized",
                "assertion_rejected",
                "verification_failed",
                "owner_required",
                "verified_identity_required",
                "invalid_origin",
                "invalid_host",
            }
        ),
    },
    "diagnostics_outcomes_total": {
        "outcome": frozenset(
            {
                "available",
                "unavailable",
                "not_configured",
                "unknown",
                "unknown_probe_unavailable",
                "unknown_probe_failed",
                "unknown_probe_timeout",
                "unknown_effects_disabled",
            }
        ),
    },
    "health_observations_total": {
        "status": frozenset({"ok", "degraded"}),
    },
    # E08 effects-disabled boot: refused mutation/effect requests by
    # surface class only -- never the concrete route, principal or
    # session, so cardinality stays closed.
    "effects_disabled_denials_total": {
        "surface": frozenset({"ui_api", "automation", "other"}),
    },
    # E08 closed query contract: refused unknown-parameter requests
    # by surface class only -- never the parameter name or route.
    "unknown_query_parameter_denials_total": {
        "surface": frozenset({"ui_api", "automation"}),
    },
    # E08 typed router refusals: 404/405 on the machine surfaces by
    # surface class and reason only -- never the path or method.
    "router_refusals_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
        "reason": frozenset({"not_found", "method_not_allowed"}),
    },
    # E08 Content-Type contract: refused request bodies whose declared
    # media type is not the one the endpoint reads, by surface class
    # only -- never the declared type, route or principal.
    "unsupported_media_type_denials_total": {
        "surface": frozenset({"ui_api", "automation", "other"}),
    },
    # E08 unexpected-body contract: refused bodies on routes whose
    # handler never reads one, by surface class only -- never the
    # route, body or principal.
    "unexpected_body_denials_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
    },
    # E08 Accept contract: refused response negotiations by surface
    # class and reason only -- never the declared type, route or
    # principal.
    "accept_denials_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
        "reason": frozenset({"not_acceptable", "invalid_accept"}),
    },
    # E08 conditional-request contract: refused declared
    # preconditions nobody evaluates, by surface class and reason
    # only -- never the declared value, route or principal.
    "conditional_request_denials_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
        "reason": frozenset({"unsupported_precondition", "duplicate_if_match"}),
    },
    # E08 declared-client-intent contract: refused preferences,
    # expectations and only-if-cached declarations nobody
    # evaluates, by surface class and reason only -- never the
    # declared value, route or principal.
    "client_intent_denials_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
        "reason": frozenset(
            {"unsupported_preference", "unsupported_expectation", "only_if_cached"}
        ),
    },
    # E08 Content-Encoding contract: refused declared body codings
    # nobody applies, by surface class and reason only -- never the
    # declared coding, route or principal.
    "content_encoding_denials_total": {
        "surface": frozenset({"ui_api", "automation", "health"}),
        "reason": frozenset({"unsupported_content_encoding", "duplicate_content_encoding"}),
    },
    # E08 request resource bounds: connections/requests refused for
    # exceeding the head/body deadlines or the aggregate bounds
    # (concurrent connections, pipelined queue, total head size,
    # SSE subscribers, long-handler admission, provider instances),
    # by reason only -- never the remote address, route or
    # principal (a head timeout has none).
    "request_resource_denials_total": {
        "reason": frozenset(
            {
                "head_timeout",
                "body_timeout",
                "head_count",
                "head_bytes",
                "pipeline_limit",
                "connection_limit",
                "subscriber_limit",
                "handler_limit",
                "approval_limit",
                "provider_limit",
            }
        ),
    },
}


class MetricsRegistry:
    """Thread-safe monotonic counters over the closed definitions.

    Increments happen on the event loop (auth, health) and may race
    with snapshot reads; a plain lock keeps every count exact.
    """

    def __init__(
        self,
        definitions: dict[str, dict[str, frozenset[str]]] | None = None,
    ) -> None:
        self._definitions = definitions if definitions is not None else METRIC_DEFINITIONS
        self._lock = threading.Lock()
        self._started_at = datetime.now(UTC)
        self._counts: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
        for name, labels in self._definitions.items():
            label_names = sorted(labels)
            for values in itertools.product(*(sorted(labels[n]) for n in label_names)):
                self._counts[(name, tuple(zip(label_names, values, strict=True)))] = 0

    @property
    def started_at(self) -> datetime:
        return self._started_at

    def increment(self, name: str, **labels: str) -> None:
        definition = self._definitions.get(name)
        if definition is None:
            raise ValueError(f"unregistered metric: {name!r}")
        if set(labels) != set(definition):
            raise ValueError(
                f"metric {name!r} labels must be {sorted(definition)}, got {sorted(labels)}"
            )
        for label, value in labels.items():
            if value not in definition[label]:
                raise ValueError(f"metric {name!r} label {label!r} value not registered: {value!r}")
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counts[key] += 1

    def snapshot(self) -> dict[str, JSONValue]:
        with self._lock:
            counts = dict(self._counts)
        metrics: dict[str, JSONValue] = {}
        for name in sorted(self._definitions):
            series: list[JSONValue] = [
                {"labels": dict(label_items), "value": value}
                for (metric_name, label_items), value in sorted(counts.items())
                if metric_name == name
            ]
            metrics[name] = series
        return {
            "scope": "process",
            "reset": "process_restart",
            "started_at": self._started_at.isoformat(),
            "metrics": metrics,
        }


_REGISTRY = MetricsRegistry()


def increment_metric(name: str, **labels: str) -> None:
    """Increment one registered counter in the process registry."""
    _REGISTRY.increment(name, **labels)


def metrics_snapshot() -> dict[str, JSONValue]:
    """Snapshot of the process registry; see module docstring."""
    return _REGISTRY.snapshot()
