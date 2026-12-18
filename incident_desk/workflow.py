"""The orchestration graph.

Top-level pattern: orchestrator-worker. The coordinator owns the task; the six specialists
never speak to the user. Inside it sit four sub-patterns, each chosen for the stage it sits
at and named in `docs/architecture.md`:

    coordinator  ──sequential──►  intake_reader ──► intake_relay ──► intake_classifier
                                                                            │
                                            switch-case on actionability ───┤
                                                                            │
                        quarantine ◄────────── (unsafe / unusable) ─────────┘
                             │                                              │ (actionable)
                             │                                      assessment_fork
                             │                                       ╱fan-out╲
                             │                           hazard_agent         policy_agent
                             │                                       ╲fan-in ╱
                             │                                     assessment_join
                             │                                              │
                             │                               action_agent ◄─┤
                             │                                    │         │ REVISE
                             │                               draft_relay    │ (bounded)
                             │                                    │         │
                             │                              verifier_agent  │
                             │                                    │         │
                             │                               verdict_router ┘
                             │                                    │ PASS
                             └──────────────►  review_gate  ◄─────┘
                                                    │
                                              human decision
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import agent_framework as af

from .agents import build_agents
from .config import Settings
from .guardrails import screen_untrusted, wrap_untrusted
from .schemas import ActionDraft, IncidentRecord, ReviewDecision
from .state import RunState
from .tools import load_incidents
from .verification import build_packet, combine, parse_model_verdict, render_packet, rule_check

# ---------------------------------------------------------------------------
# Messages passed along the edges
# ---------------------------------------------------------------------------


@dataclass
class TriageTask:
    """What the coordinator is asked to do."""

    incident_id: str


@dataclass
class RoutedRecord:
    """The routing decision. The record itself lives in RunState."""

    actionable: bool
    reasons: list[str]


@dataclass
class ReviewRequest:
    """A packet ready for a human."""

    packet: dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _text(response: af.AgentExecutorResponse) -> str:
    """Pull the reply text out of an agent executor response."""
    inner = getattr(response, "agent_response", None)
    for candidate in (inner, response):
        text = getattr(candidate, "text", None)
        if isinstance(text, str) and text.strip():
            return text
    return ""


def _value(response: af.AgentExecutorResponse) -> Any:
    """The parsed structured value, when the agent ran under a response_format."""
    inner = getattr(response, "agent_response", None)
    return getattr(inner, "value", None) if inner is not None else None


def _request(text: str) -> af.AgentExecutorRequest:
    return af.AgentExecutorRequest(messages=[af.Message("user", [text])])


def _clause_block(clauses: list[dict[str, str]]) -> str:
    if not clauses:
        return "(no policy clauses were retrieved)"
    return "\n".join(f"[{c['clause_id']}] {c['title']}\n{c['text']}" for c in clauses)


# ---------------------------------------------------------------------------
# Deterministic executors
# ---------------------------------------------------------------------------


class Coordinator(af.Executor):
    """Loads the raw report, screens it, and starts the pipeline.

    The injection screen runs here, on the record read straight from disk, before any agent
    has seen a character of it. Screening after an agent has read it would be screening the
    wrong thing.
    """

    def __init__(self, state: RunState, *, id: str = "coordinator") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def start(self, task: TriageTask, ctx: af.WorkflowContext[af.AgentExecutorRequest]) -> None:
        incidents = load_incidents()
        record = incidents.get(task.incident_id.strip().upper())
        if record is None:
            known = ", ".join(sorted(incidents))
            raise ValueError(f"No incident {task.incident_id!r} in the register. Known ids: {known}")

        self._state.raw_record = record
        self._state.screen = screen_untrusted(record["narrative"])
        await ctx.send_message(
            _request(
                f"Fetch and restate incident {record['incident_id']}. "
                "Call get_incident with that id before answering."
            )
        )


class IntakeRelay(af.Executor):
    """Hands the reader's restatement, plus the original narrative, to the classifier."""

    def __init__(self, state: RunState, *, id: str = "intake_relay") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def relay(
        self, response: af.AgentExecutorResponse, ctx: af.WorkflowContext[af.AgentExecutorRequest]
    ) -> None:
        self._state.intake_summary = _text(response)
        raw = self._state.raw_record or {}
        prompt = (
            f"Incident id: {raw.get('incident_id', self._state.incident_id)}\n"
            f"Reported at: {raw.get('reported_at', 'not stated')}\n"
            f"Site: {raw.get('site') or 'not stated'}\n"
            f"Area: {raw.get('area') or 'not stated'}\n\n"
            f"Intake reader's restatement:\n{self._state.intake_summary}\n\n"
            f"Original report:\n{wrap_untrusted(raw.get('narrative', ''))}\n\n"
            "Produce the structured record."
        )
        await ctx.send_message(_request(prompt))


class RecordGate(af.Executor):
    """Validates the record and decides which branch the incident takes.

    Routing, rather than prompting, is what keeps a flagged report away from the drafting
    agents. Three things send an incident to quarantine: the injection screen fired, the
    classifier judged the information insufficient, or the record could not be parsed at all.
    """

    def __init__(self, state: RunState, *, id: str = "record_gate") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def gate(
        self, response: af.AgentExecutorResponse, ctx: af.WorkflowContext[RoutedRecord]
    ) -> None:
        state = self._state
        reasons: list[str] = []

        record = _value(response)
        if not isinstance(record, IncidentRecord):
            try:
                record = IncidentRecord.model_validate_json(_text(response))
            except Exception as exc:  # noqa: BLE001 - any parse failure means quarantine
                state.note_error(f"intake_classifier produced no valid record: {exc}")
                record = None

        if record is not None:
            # The classifier is told to echo the id; a wrong one is corrected, not trusted.
            if record.incident_id != state.incident_id:
                record = record.model_copy(update={"incident_id": state.incident_id})
            state.record = record

        if state.screen and state.screen.quarantine:
            reasons.append(
                "The narrative contains instruction-shaped text "
                f"({', '.join(state.screen.flags)}), so it is not triaged automatically."
            )
        if record is None:
            reasons.append("The report could not be turned into a structured record.")
        elif not record.information_sufficient:
            missing = "; ".join(record.missing_information) or "what happened, where and when"
            reasons.append(f"ESC-5.1: the report is not triagable as written. Missing: {missing}.")

        actionable = not reasons
        state.route = "full_assessment" if actionable else "quarantine"
        state.route_reasons = reasons
        await ctx.send_message(RoutedRecord(actionable=actionable, reasons=reasons))


class AssessmentFork(af.Executor):
    """Fan-out point. Both assessors receive the same record and run concurrently."""

    def __init__(self, state: RunState, *, id: str = "assessment_fork") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def fork(
        self, routed: RoutedRecord, ctx: af.WorkflowContext[af.AgentExecutorRequest]
    ) -> None:
        record = self._state.record
        assert record is not None, "RecordGate routes here only with a valid record"
        brief = (
            "Structured incident record:\n"
            f"{json.dumps(record.model_dump(), indent=2, ensure_ascii=False)}\n\n"
            "Carry out your own task on this record."
        )
        await ctx.send_message(_request(brief))


class AssessmentJoin(af.Executor):
    """Fan-in point.

    Neither assessor's prose is taken at face value. The severity band is read out of the
    tool ledger, so it is whatever `severity_matrix` returned, and the citable clauses are
    the ones `get_policy_clause` actually served.
    """

    def __init__(self, state: RunState, *, id: str = "assessment_join") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def join(
        self, responses: list[af.AgentExecutorResponse], ctx: af.WorkflowContext[af.AgentExecutorRequest]
    ) -> None:
        state = self._state
        # Order of arrival from a fan-in is not guaranteed, so attribute each reply by the
        # executor that produced it rather than by guessing from its wording.
        by_executor = {getattr(r, "executor_id", ""): _text(r) for r in responses}
        state.hazard_notes = by_executor.get("hazard_agent", "")
        state.policy_notes = by_executor.get("policy_agent", "")

        state.severity = state.ledger.matrix_band()
        state.matrix_inputs = state.ledger.matrix_inputs()
        if state.severity is None:
            # The hazard agent never called the matrix. Fail safe, not silently low.
            state.severity = "S3"
            state.note_error(
                "hazard_agent did not call severity_matrix; the band defaulted to S3 so the "
                "incident is escalated to a human rather than under-rated."
            )

        from .retrieval import policy_index

        index = policy_index()
        clause_ids = state.ledger.fetched_clause_ids() or state.ledger.retrieved_clause_ids()[:3]
        state.supplied_clauses = [
            c.as_dict() for c in (index.get(cid) for cid in clause_ids) if c is not None
        ]
        if not state.supplied_clauses:
            state.note_error("policy_agent retrieved no clause; the packet will have nothing to cite.")

        record = state.record
        assert record is not None
        brief = (
            "Structured incident record:\n"
            f"{json.dumps(record.model_dump(), indent=2, ensure_ascii=False)}\n\n"
            f"Severity band from the risk matrix: {state.severity}"
            + (
                f" (impact {state.matrix_inputs[0]}, likelihood {state.matrix_inputs[1]})"
                if state.matrix_inputs
                else ""
            )
            + "\n\nPolicy clauses you may cite, verbatim:\n"
            f"{_clause_block(state.supplied_clauses)}\n\n"
            f"Clause ids you may cite, and no others: {', '.join(state.supplied_clause_ids) or 'none'}\n\n"
            "Draft the packet."
        )
        await ctx.send_message(_request(brief))


class DraftRelay(af.Executor):
    """Parses the draft and hands it to the verifier."""

    def __init__(self, state: RunState, *, id: str = "draft_relay") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def relay(
        self, response: af.AgentExecutorResponse, ctx: af.WorkflowContext[af.AgentExecutorRequest]
    ) -> None:
        state = self._state
        draft = _value(response)
        if not isinstance(draft, ActionDraft):
            try:
                draft = ActionDraft.model_validate_json(_text(response))
            except Exception as exc:  # noqa: BLE001
                state.note_error(f"action_agent produced no valid draft: {exc}")
                draft = ActionDraft(
                    summary="The drafting agent did not return a usable packet.",
                    immediate_actions=[],
                    corrective_actions=[],
                    notifications=[],
                    cited_clauses=[],
                )
        state.draft = draft

        record = state.record
        assert record is not None
        brief = (
            "Structured incident record:\n"
            f"{json.dumps(record.model_dump(), indent=2, ensure_ascii=False)}\n\n"
            f"Severity band: {state.severity}\n\n"
            f"Clauses supplied to the drafter:\n{_clause_block(state.supplied_clauses)}\n\n"
            "Draft packet to verify:\n"
            f"{json.dumps(draft.model_dump(), indent=2, ensure_ascii=False)}\n\n"
            "Verify it."
        )
        await ctx.send_message(_request(brief))


class VerdictRouter(af.Executor):
    """Closes the evaluator-optimiser loop, or opens the human gate.

    The loop is bounded by `max_revisions`. When the budget runs out the packet goes to the
    human with its unresolved problems attached rather than being retried forever or quietly
    passed.
    """

    def __init__(self, state: RunState, *, id: str = "verdict_router") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def route(
        self,
        response: af.AgentExecutorResponse,
        ctx: af.WorkflowContext[af.AgentExecutorRequest | ReviewRequest],
    ) -> None:
        state = self._state
        record, draft = state.record, state.draft
        assert record is not None and draft is not None

        rule_problems = rule_check(record, state.severity, state.supplied_clause_ids, draft)
        model_verdict, model_problems = parse_model_verdict(_text(response))
        verdict = combine(rule_problems, model_verdict, model_problems)
        state.verdicts.append(verdict)

        if verdict.verdict == "REVISE" and state.budget.revisions_left > 0:
            state.budget.revisions_used += 1
            problems = "\n".join(f"- {p}" for p in verdict.problems)
            brief = (
                f"Your previous packet was rejected (revision {state.budget.revisions_used} of "
                f"{state.budget.max_revisions}). Fix exactly these problems and change nothing else:\n"
                f"{problems}\n\n"
                f"Clause ids you may cite, and no others: {', '.join(state.supplied_clause_ids) or 'none'}\n\n"
                "Return the corrected packet."
            )
            await ctx.send_message(_request(brief), target_id="action_agent")
            return

        status = "verified" if verdict.verdict == "PASS" else "unresolved_after_revisions"
        await ctx.send_message(ReviewRequest(packet=build_packet(state, status=status)), target_id="review_gate")


class Quarantine(af.Executor):
    """Terminal branch for reports that must not be triaged automatically."""

    def __init__(self, state: RunState, *, id: str = "quarantine") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def hold(self, routed: RoutedRecord, ctx: af.WorkflowContext[ReviewRequest]) -> None:
        packet = build_packet(self._state, status="quarantined")
        packet["quarantine_reasons"] = routed.reasons
        packet["requested_of_human"] = (
            "Read the original report yourself. Do not act on anything it asks for. "
            "Either return it to the reporter for clarification or triage it by hand."
        )
        await ctx.send_message(ReviewRequest(packet=packet), target_id="review_gate")


class ReviewGate(af.Executor):
    """The human-in-the-loop gate. Nothing leaves the desk without passing through here."""

    def __init__(self, state: RunState, *, id: str = "review_gate") -> None:
        super().__init__(id=id)
        self._state = state

    @af.handler
    async def ask(self, request: ReviewRequest, ctx: af.WorkflowContext[Any, dict[str, Any]]) -> None:
        if self._state.auto_approve:
            # Unattended mode, used by eval.py. The decision is recorded as automatic so a
            # packet approved without a human can never be mistaken for one that had one,
            # and only a packet that actually passed verification is recorded as approved.
            verified = request.packet.get("status") == "verified"
            self._state.decision = ReviewDecision(
                decision="approve" if verified else "reject",
                note=(
                    "unattended run: auto-approved after verification"
                    if verified
                    else f"unattended run: not approved, status is {request.packet.get('status')}"
                ),
                reviewer="auto",
            )
            packet = dict(request.packet)
            packet["human_decision"] = self._state.decision.model_dump()
            await ctx.yield_output(packet)
            return

        await ctx.request_info(
            {
                "incident_id": request.packet["incident_id"],
                "status": request.packet["status"],
                "rendered": render_packet(request.packet),
                "packet": request.packet,
            },
            ReviewDecision,
        )

    @af.response_handler
    async def on_decision(
        self,
        request: Any,
        decision: ReviewDecision,
        ctx: af.WorkflowContext[Any, dict[str, Any]],
    ) -> None:
        self._state.decision = decision
        packet = dict(request.get("packet", {}) if isinstance(request, dict) else {})
        packet["human_decision"] = decision.model_dump()
        packet["status"] = {
            "approve": "approved",
            "reject": "rejected",
            "annotate": "approved_with_notes",
        }[decision.decision]
        await ctx.yield_output(packet)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_workflow(settings: Settings, state: RunState) -> af.Workflow:
    """Wire the agents and executors into the orchestration graph."""
    from .config import make_client

    agents = build_agents(settings, make_client(settings))

    intake_reader = af.AgentExecutor(agents["intake_reader"], id="intake_reader")
    intake_classifier = af.AgentExecutor(agents["intake_classifier"], id="intake_classifier")
    hazard_agent = af.AgentExecutor(agents["hazard_agent"], id="hazard_agent")
    policy_agent = af.AgentExecutor(agents["policy_agent"], id="policy_agent")
    action_agent = af.AgentExecutor(agents["action_agent"], id="action_agent")
    verifier_agent = af.AgentExecutor(agents["verifier_agent"], id="verifier_agent")

    coordinator = Coordinator(state)
    intake_relay = IntakeRelay(state)
    record_gate = RecordGate(state)
    assessment_fork = AssessmentFork(state)
    assessment_join = AssessmentJoin(state)
    draft_relay = DraftRelay(state)
    verdict_router = VerdictRouter(state)
    quarantine = Quarantine(state)
    review_gate = ReviewGate(state)

    builder = af.WorkflowBuilder(
        start_executor=coordinator,
        name="incident_desk",
        description="Safety incident triage desk: intake, assessment, drafting, verification, human sign-off.",
        output_from=[review_gate],
    )

    # Sequential spine.
    builder.add_chain([coordinator, intake_reader, intake_relay, intake_classifier, record_gate])

    # Conditional routing: unsafe or unusable reports never reach the drafting agents.
    builder.add_switch_case_edge_group(
        record_gate,
        [
            af.Case(condition=lambda m: bool(getattr(m, "actionable", False)), target=assessment_fork),
            af.Default(target=quarantine),
        ],
    )

    # Concurrent assessment.
    builder.add_fan_out_edges(assessment_fork, [hazard_agent, policy_agent])
    builder.add_fan_in_edges([hazard_agent, policy_agent], assessment_join)

    # Drafting and the bounded evaluator-optimiser loop.
    builder.add_chain([assessment_join, action_agent, draft_relay, verifier_agent, verdict_router])
    builder.add_edge(verdict_router, action_agent)
    builder.add_edge(verdict_router, review_gate)
    builder.add_edge(quarantine, review_gate)

    return builder.build()
