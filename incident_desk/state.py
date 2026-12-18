"""The shared state of one triage run.

Every executor in the graph holds a reference to the same `RunState`. The framework offers
per-executor state through the workflow context, but a triage packet is assembled from facts
produced at five different nodes, so one explicit object that each node writes to is easier
to reason about and to test than a key-value store threaded through the context. One
`RunState` exists per incident; nothing is carried between incidents, which is what makes two
runs on the same input comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from .guardrails import Budget, ScreenResult
from .schemas import ActionDraft, IncidentRecord, ReviewDecision, Verdict
from .tools import ToolLedger


@dataclass
class RunState:
    """Everything one triage run accumulates."""

    incident_id: str
    budget: Budget
    ledger: ToolLedger
    auto_approve: bool = False

    started_at: float = field(default_factory=perf_counter)

    # Filled in as the graph runs.
    raw_record: dict[str, Any] | None = None
    screen: ScreenResult | None = None
    intake_summary: str = ""
    record: IncidentRecord | None = None
    route: str = ""
    route_reasons: list[str] = field(default_factory=list)
    hazard_notes: str = ""
    severity: str | None = None
    matrix_inputs: tuple[str, str] | None = None
    policy_notes: str = ""
    supplied_clauses: list[dict[str, str]] = field(default_factory=list)
    draft: ActionDraft | None = None
    verdicts: list[Verdict] = field(default_factory=list)
    decision: ReviewDecision | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def elapsed_s(self) -> float:
        return round(perf_counter() - self.started_at, 2)

    @property
    def supplied_clause_ids(self) -> list[str]:
        return [c["clause_id"] for c in self.supplied_clauses]

    @property
    def final_verdict(self) -> Verdict | None:
        return self.verdicts[-1] if self.verdicts else None

    def note_error(self, message: str) -> None:
        self.errors.append(message)
