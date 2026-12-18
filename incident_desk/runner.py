"""Running one incident through the graph, including the human gate.

`triage()` is the single entry point used by both `main.py` and `eval.py`, so the evaluated
system is the shipped system. The human gate is a pause and resume: the workflow emits a
request, the caller supplies a decision, and the workflow continues from where it stopped.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import RUNS_DIR, Settings
from .guardrails import Budget, redact
from .schemas import ReviewDecision
from .state import RunState
from .tools import ToolLedger, set_ledger
from .verification import build_packet
from .workflow import TriageTask, build_workflow

#: A callback that turns a review request into a decision.
Decider = Callable[[dict[str, Any]], ReviewDecision]


async def triage(
    incident_id: str,
    settings: Settings,
    *,
    auto_approve: bool = False,
    decide: Decider | None = None,
) -> dict[str, Any]:
    """Triage one incident and return its packet.

    Args:
        incident_id: Id in the register, e.g. ``INC-0002``.
        settings: Run configuration.
        auto_approve: Skip the human gate and record the approval as automatic. Used by the
            evaluation harness; never a default for interactive use.
        decide: Called with each review request when `auto_approve` is false.

    Returns:
        The packet as a plain dict, always. A failure anywhere in the graph becomes a packet
        with status ``failed`` and the error attached, because a desk that crashes tells the
        operator nothing.

    """
    budget = Budget(max_tool_calls=settings.max_tool_calls, max_revisions=settings.max_revisions)
    ledger = ToolLedger(budget=budget)
    set_ledger(ledger)

    state = RunState(
        incident_id=incident_id.strip().upper(),
        budget=budget,
        ledger=ledger,
        auto_approve=auto_approve,
    )

    try:
        workflow = build_workflow(settings, state)
        result = await workflow.run(TriageTask(incident_id=state.incident_id))

        # Human-in-the-loop: keep answering requests until the graph stops asking.
        while True:
            requests = result.get_request_info_events()
            if not requests:
                break
            if auto_approve or decide is None:
                raise RuntimeError(
                    "The workflow asked for a human decision but no decider was supplied."
                )
            responses = {r.request_id: decide(dict(r.data)) for r in requests}
            result = await workflow.run(responses=responses)

        outputs = result.get_outputs()
        if outputs:
            packet = outputs[-1]
            if isinstance(packet, dict):
                return packet
        state.note_error("The workflow finished without producing a packet.")
        return build_packet(state, status="no_output")

    except Exception as exc:  # noqa: BLE001 - the CLI must never show a bare traceback
        state.note_error(f"{type(exc).__name__}: {redact(str(exc), settings.redactions)}")
        return build_packet(state, status="failed")


def save_packet(packet: dict[str, Any], settings: Settings, *, directory: Path | None = None) -> Path:
    """Write an approved packet to disk, with secrets stripped.

    This is the only write in the system and it happens after the gate, never inside an
    agent. No agent holds a tool that can reach it.
    """
    target_dir = directory or RUNS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = packet.get("generated_at", "").replace(":", "").replace("-", "")
    path = target_dir / f"{packet['incident_id']}_{stamp or 'packet'}.json"
    body = json.dumps(packet, indent=2, ensure_ascii=False)
    path.write_text(redact(body, settings.redactions), encoding="utf-8")
    return path
