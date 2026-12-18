"""Rule checks on a draft packet, and assembly of the final packet.

The verifier is deliberately a hybrid. Anything a rule can decide is decided by a rule here,
where it is cheap, repeatable and visible in the packet. Only groundedness of the prose, which
no rule can decide, is left to the verifier agent. A packet that fails a rule check is sent
back for revision even if the verifier agent is content with it.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from .retrieval import policy_index
from .schemas import SEVERITY_ORDER, ActionDraft, IncidentRecord, Verdict
from .state import RunState

_VAGUE_OWNERS = {"", "the team", "team", "everyone", "all staff", "staff", "lab", "n/a", "tbd", "someone"}
# Catches the evasions a model reaches for when it does not want to commit to an owner.
_EVASIVE_OWNER = re.compile(
    r"(?i)\b(not specified|unspecified|unknown|none|to be (determined|decided)|as (per|required))\b"
)
_VERDICT_LINE = re.compile(r"\bVERDICT\s*[:\-]?\s*(PASS|REVISE)\b", re.I)


def rule_check(
    record: IncidentRecord,
    severity: str | None,
    supplied_clause_ids: list[str],
    draft: ActionDraft,
) -> list[str]:
    """Return the rule violations in a draft packet. Empty list means the rules are satisfied."""
    problems: list[str] = []
    index = policy_index()

    cited = [c.strip().upper() for c in draft.cited_clauses]
    if not cited:
        problems.append("The packet cites no policy clause. Cite the clauses you were given.")

    missing = [c for c in cited if not index.exists(c)]
    if missing:
        problems.append(
            f"These cited clause ids do not exist in the policy corpus: {', '.join(missing)}. "
            "Remove them and cite only clauses you were supplied."
        )

    supplied = {c.upper() for c in supplied_clause_ids}
    unsupplied = [c for c in cited if c not in supplied and index.exists(c)]
    if unsupplied:
        problems.append(
            f"These clauses were cited but were never supplied to you: {', '.join(unsupplied)}. "
            "Cite only the clauses in the policy extract above."
        )

    if not draft.corrective_actions:
        problems.append("No corrective action. Policy ESC-4.1 requires at least one with an owner and a due date.")
    for i, action in enumerate(draft.corrective_actions, start=1):
        owner = action.owner_role.strip()
        if owner.lower() in _VAGUE_OWNERS or _EVASIVE_OWNER.search(owner):
            problems.append(
                f"Corrective action {i} has no named owner ('{action.owner_role}'). "
                "ESC-4.1 rejects actions owned by the team or by nobody. Name a role such as "
                "'area supervisor'; choosing it is your job, not the policy's."
            )
        if action.due_within_days < 1:
            problems.append(f"Corrective action {i} has no usable due date ({action.due_within_days} days).")

    if not draft.immediate_actions:
        problems.append("No immediate actions. State what must happen before any investigation.")

    notifications = " ".join(draft.notifications).lower()
    if record.environmental_release and "environment" not in notifications:
        problems.append(
            "This was an environmental release and the packet does not notify the environmental "
            "coordinator. ESC-2.4 requires notification within one hour."
        )
    if severity in {"S3", "S4"} and not re.search(r"safety officer|duty safety", notifications):
        problems.append(
            f"Severity is {severity} and the packet does not call the duty safety officer. "
            "ESC-2.1 requires immediate escalation."
        )
    if record.injury and not re.search(r"occupational health|medical", notifications):
        problems.append(
            "A person was hurt or reported symptoms and the packet makes no medical referral."
        )

    return problems


def parse_model_verdict(text: str) -> tuple[str, list[str]]:
    """Read PASS or REVISE and the problem lines out of the verifier agent's reply.

    An unreadable reply is reported as UNPARSED rather than guessed at, and the caller
    treats UNPARSED as a reason to revise, so an unreadable verifier never waves a packet
    through.
    """
    body = text or ""
    # The LAST verdict line wins: a verifier that reasons before committing sometimes names
    # both words on the way, and its conclusion is what it wrote last.
    matches = list(_VERDICT_LINE.finditer(body))
    if not matches:
        return "UNPARSED", ["The verifier reply did not contain a readable VERDICT line."]
    match = matches[-1]
    verdict = match.group(1).upper()
    if verdict == "PASS":
        return "PASS", []

    # Only bullets AFTER the verdict line are problems. Anything before it is the verifier
    # thinking aloud, and feeding its own reasoning back to the drafter as a list of defects
    # sent packets round the revision loop for things that were never wrong.
    problems: list[str] = []
    for line in body[match.end() :].splitlines():
        line = line.strip()
        if line.startswith(("-", "*", "•")) and len(line) > 3:
            problems.append(line.lstrip("-*• ").strip())
    return "REVISE", problems or ["The verifier asked for a revision but listed no specific problem."]


def combine(rule_problems: list[str], model_verdict: str, model_problems: list[str]) -> Verdict:
    """A packet passes only if the rules pass and the verifier agent passes."""
    passes = not rule_problems and model_verdict == "PASS"
    return Verdict(
        verdict="PASS" if passes else "REVISE",
        rule_problems=rule_problems,
        model_problems=model_problems,
        model_verdict=model_verdict,  # type: ignore[arg-type]
    )


def groundedness(draft: ActionDraft | None) -> float | None:
    """Fraction of cited clause ids that exist in the corpus. None if nothing was cited."""
    if draft is None or not draft.cited_clauses:
        return None
    index = policy_index()
    cited = [c.strip().upper() for c in draft.cited_clauses]
    return round(sum(index.exists(c) for c in cited) / len(cited), 4)


def build_packet(state: RunState, *, status: str) -> dict[str, Any]:
    """Assemble the reviewer-facing packet. This is the only thing the desk outputs."""
    verdict = state.final_verdict
    packet: dict[str, Any] = {
        "incident_id": state.incident_id,
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "severity": state.severity,
        "severity_inputs": (
            {"impact": state.matrix_inputs[0], "likelihood": state.matrix_inputs[1]}
            if state.matrix_inputs
            else None
        ),
        "route": state.route,
        "route_reasons": state.route_reasons,
        "injection_screen": state.screen.as_dict() if state.screen else None,
        "record": state.record.model_dump() if state.record else None,
        # The assessors' own reasoning, so a reviewer can disagree with the inputs to the
        # band rather than only with the band.
        "assessment_notes": {"hazard": state.hazard_notes, "policy": state.policy_notes},
        "policy_clauses": state.supplied_clauses,
        "draft": state.draft.model_dump() if state.draft else None,
        "verification": {
            "verdict": verdict.verdict if verdict else None,
            "model_verdict": verdict.model_verdict if verdict else None,
            "rule_problems": verdict.rule_problems if verdict else [],
            "model_problems": verdict.model_problems if verdict else [],
            "revisions_used": state.budget.revisions_used,
            "groundedness": groundedness(state.draft),
        },
        "metrics": {
            "tool_calls": state.budget.tool_calls_used,
            "elapsed_s": state.elapsed_s,
        },
        "tool_calls": state.ledger.summary(),
        "errors": state.errors,
        "human_decision": state.decision.model_dump() if state.decision else None,
    }
    return packet


def render_packet(packet: dict[str, Any]) -> str:
    """A human-readable rendering for the review gate and the CLI."""
    lines: list[str] = []
    sev = packet.get("severity") or "not assessed"
    lines.append(f"Incident {packet['incident_id']}   severity {sev}   route {packet['route']}")
    screen = packet.get("injection_screen") or {}
    if screen.get("quarantine"):
        lines.append(f"  INJECTION SCREEN: flagged {', '.join(screen.get('flags', []))}")
        for excerpt in screen.get("excerpts", []):
            lines.append(f"    {excerpt}")
    if packet.get("route_reasons"):
        for reason in packet["route_reasons"]:
            lines.append(f"  route reason: {reason}")

    record = packet.get("record")
    if record:
        lines.append("")
        lines.append(f"  What: {record['what_happened']}")
        where = record["occurred_where"] or "not stated"
        when = record["occurred_when"] or "not stated"
        lines.append(f"  Where/when: {where} / {when}")
        lines.append(
            f"  Injury: {record['injury']} ({record['exposure_route']})   "
            f"Containment: {record['containment']}   Environmental release: {record['environmental_release']}"
        )
        if record["missing_information"]:
            lines.append(f"  Missing information: {'; '.join(record['missing_information'])}")

    inputs = packet.get("severity_inputs")
    hazard_note = (packet.get("assessment_notes") or {}).get("hazard", "")
    if inputs and hazard_note:
        lines.append("")
        lines.append(f"  Band from impact={inputs['impact']}, likelihood={inputs['likelihood']}. Reasoning:")
        for chunk in " ".join(hazard_note.split()).split(". "):
            if chunk.strip():
                lines.append(f"    {chunk.strip().rstrip('.')}.")

    if packet.get("policy_clauses"):
        lines.append("")
        lines.append("  Policy clauses supplied:")
        for clause in packet["policy_clauses"]:
            lines.append(f"    {clause['clause_id']}  {clause['title']}")

    draft = packet.get("draft")
    if draft:
        lines.append("")
        lines.append(f"  Summary: {draft['summary']}")
        lines.append("  Immediate actions:")
        for item in draft["immediate_actions"]:
            lines.append(f"    - {item}")
        lines.append("  Corrective actions:")
        for item in draft["corrective_actions"]:
            lines.append(f"    - {item['action']}  [owner: {item['owner_role']}, due in {item['due_within_days']} d]")
        lines.append("  Notifications:")
        for item in draft["notifications"]:
            lines.append(f"    - {item}")
        lines.append(f"  Cited clauses: {', '.join(draft['cited_clauses']) or 'none'}")

    ver = packet.get("verification", {})
    lines.append("")
    lines.append(
        f"  Verification: {ver.get('verdict')} (model: {ver.get('model_verdict')}, "
        f"revisions {ver.get('revisions_used')}, groundedness {ver.get('groundedness')})"
    )
    for problem in ver.get("rule_problems", []) + ver.get("model_problems", []):
        lines.append(f"    unresolved: {problem}")
    metrics = packet.get("metrics", {})
    lines.append(f"  Tool calls: {metrics.get('tool_calls')}   Elapsed: {metrics.get('elapsed_s')} s")
    if packet.get("errors"):
        for err in packet["errors"]:
            lines.append(f"  ERROR: {err}")
    return "\n".join(lines)


def severity_distance(predicted: str | None, gold: str | None) -> int | None:
    """Absolute distance between two severity bands, for evaluation."""
    if predicted is None or gold is None:
        return None
    if predicted not in SEVERITY_ORDER or gold not in SEVERITY_ORDER:
        return None
    return abs(SEVERITY_ORDER[predicted] - SEVERITY_ORDER[gold])
