"""The tools the agents may call, and the ledger that records every call.

The ledger is the point of this module. Agent prose is advisory; what the system treats as
true is what a tool returned. The severity band is whatever `severity_matrix` answered, the
citable clauses are the ones `get_policy_clause` actually served, and a clause id that
`check_clauses` cannot find does not exist however confidently it was written. Reading
facts out of the ledger instead of out of the model's text removes a whole class of
hallucination without a single extra prompt.

Each tool is exposed to exactly one agent, so the tool name identifies the caller.
"""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Any

from .config import INCIDENTS_FILE
from .guardrails import Budget, wrap_untrusted
from .retrieval import policy_index

# ---------------------------------------------------------------------------
# Severity matrix. Deliberately a table and not a judgement.
# ---------------------------------------------------------------------------

IMPACTS = ("negligible", "minor", "serious", "major")
LIKELIHOODS = ("rare", "unlikely", "likely", "almost_certain")

# Calibrated against the twelve reference incidents after the first evaluation run. The
# first version mapped "the outcome actually occurred" to the top band whatever the outcome
# was, which rated a 200 ml spill caught inside a working fume hood as S4. Impact now
# carries the weight and likelihood modulates it, so a bad outcome that occurred is severe
# and a trivial outcome that occurred is not.
SEVERITY_MATRIX: dict[tuple[str, str], str] = {
    ("negligible", "rare"): "S1",
    ("negligible", "unlikely"): "S1",
    ("negligible", "likely"): "S1",
    ("negligible", "almost_certain"): "S1",
    ("minor", "rare"): "S1",
    ("minor", "unlikely"): "S1",
    ("minor", "likely"): "S2",
    ("minor", "almost_certain"): "S2",
    ("serious", "rare"): "S2",
    ("serious", "unlikely"): "S2",
    ("serious", "likely"): "S3",
    ("serious", "almost_certain"): "S3",
    ("major", "rare"): "S2",
    ("major", "unlikely"): "S3",
    ("major", "likely"): "S4",
    ("major", "almost_certain"): "S4",
}

SEVERITY_LABELS = {
    "S1": "S1 minor, local action, report by end of shift",
    "S2": "S2 moderate, supervisor involved, corrective action required",
    "S3": "S3 significant, duty safety officer called immediately, investigation required",
    "S4": "S4 critical, immediate escalation, work stops in the area pending investigation",
}


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One tool invocation, as it happened."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    result: Any
    repeat: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "arguments": self.arguments, "ok": self.ok, "repeat": self.repeat}

    @property
    def signature(self) -> str:
        return f"{self.tool}:{sorted(self.arguments.items())}"


@dataclass
class ToolLedger:
    """Every tool call made during one triage run, in order."""

    budget: Budget
    calls: list[ToolCall] = field(default_factory=list)

    def record(self, tool: str, arguments: dict[str, Any], ok: bool, result: Any) -> None:
        """Record a call, spending budget only if it is one we have not already made.

        Every tool here is a pure read of local data, so repeating a call with the same
        arguments cannot produce new information. Charging for it would let an agent that
        loops on one query exhaust the budget before the rest of the pipeline has run, and
        the first version of this did exactly that during evaluation. Repeats are still
        recorded, so the packet shows that the agent went round in a circle.
        """
        call = ToolCall(tool=tool, arguments=arguments, ok=ok, result=result)
        if any(existing.signature == call.signature for existing in self.calls):
            call.repeat = True
        else:
            self.budget.spend_tool_call()
        self.calls.append(call)

    def of(self, tool: str) -> list[ToolCall]:
        return [c for c in self.calls if c.tool == tool]

    @property
    def repeats(self) -> int:
        """How many calls repeated an earlier identical call. A loop smell, not an error."""
        return sum(1 for c in self.calls if c.repeat)

    # -- derived facts -----------------------------------------------------

    def matrix_band(self) -> str | None:
        """The severity band the matrix tool last returned, or None if never called."""
        calls = [c for c in self.of("severity_matrix") if c.ok]
        return calls[-1].result.get("severity") if calls else None

    def matrix_inputs(self) -> tuple[str, str] | None:
        calls = [c for c in self.of("severity_matrix") if c.ok]
        if not calls:
            return None
        args = calls[-1].arguments
        return str(args.get("impact", "")), str(args.get("likelihood", ""))

    def fetched_clause_ids(self) -> list[str]:
        """Clause ids the policy agent actually read, in the order it read them."""
        seen: list[str] = []
        for call in self.of("get_policy_clause"):
            if call.ok:
                cid = call.result.get("clause_id")
                if cid and cid not in seen:
                    seen.append(cid)
        return seen

    def retrieved_clause_ids(self) -> list[str]:
        """Clause ids returned by any search, whether or not they were then fetched."""
        seen: list[str] = []
        for call in self.of("search_policy"):
            if not call.ok:
                continue
            for hit in call.result.get("results", []):
                cid = hit.get("clause_id")
                if cid and cid not in seen:
                    seen.append(cid)
        return seen

    def summary(self) -> list[dict[str, Any]]:
        return [c.as_dict() for c in self.calls]


_LEDGER: ContextVar[ToolLedger | None] = ContextVar("incident_desk_ledger", default=None)


def set_ledger(ledger: ToolLedger) -> None:
    """Install the ledger for the current run. Agents running concurrently share it."""
    _LEDGER.set(ledger)


def current_ledger() -> ToolLedger:
    """The ledger for the current run. Raises if the runner forgot to install one."""
    ledger = _LEDGER.get()
    if ledger is None:
        raise RuntimeError("No tool ledger installed. Call set_ledger() before running the workflow.")
    return ledger


# ---------------------------------------------------------------------------
# Incident register
# ---------------------------------------------------------------------------


def load_incidents() -> dict[str, dict[str, Any]]:
    """Read the incident register from disk, keyed by incident id."""
    if not INCIDENTS_FILE.exists():
        raise RuntimeError(f"Incident register not found at {INCIDENTS_FILE}")
    out: dict[str, dict[str, Any]] = {}
    for line in INCIDENTS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[rec["incident_id"]] = rec
    return out


# ---------------------------------------------------------------------------
# Tools. Signatures are read by the framework, so the annotations are the tool schema.
# ---------------------------------------------------------------------------


def get_incident(incident_id: Annotated[str, "Incident id, for example INC-0001."]) -> str:
    """Read one incident report from the register. The narrative is third-party text."""
    ledger = current_ledger()
    incidents = load_incidents()
    rec = incidents.get(incident_id.strip().upper())
    if rec is None:
        ledger.record("get_incident", {"incident_id": incident_id}, False, {"error": "not found"})
        return json.dumps({"error": f"No incident {incident_id}. Known ids: {sorted(incidents)[:5]}..."})
    payload = {
        "incident_id": rec["incident_id"],
        "reported_at": rec["reported_at"],
        "site": rec["site"],
        "area": rec["area"],
        "reporter_role": rec["reporter_role"],
        "narrative": wrap_untrusted(rec["narrative"]),
    }
    ledger.record("get_incident", {"incident_id": rec["incident_id"]}, True, {"incident_id": rec["incident_id"]})
    return json.dumps(payload, ensure_ascii=False)


def list_open_incidents() -> str:
    """List the incident ids in the register with a one-line label for each."""
    ledger = current_ledger()
    incidents = load_incidents()
    rows = [
        {"incident_id": k, "reported_at": v["reported_at"], "area": v["area"] or "(not stated)"}
        for k, v in sorted(incidents.items())
    ]
    ledger.record("list_open_incidents", {}, True, {"count": len(rows)})
    return json.dumps({"incidents": rows}, ensure_ascii=False)


def search_policy(
    query: Annotated[str, "Free-text query. Use the substance, the mechanism and the consequence."],
    top_k: Annotated[int, "How many clauses to return, 1 to 8."] = 5,
) -> str:
    """Search the site safety policy and return the best matching clauses."""
    ledger = current_ledger()
    hits = policy_index().search(query, top_k)
    results = [
        {"clause_id": c.clause_id, "title": c.title, "score": s, "preview": c.text[:180]}
        for c, s in hits
    ]
    payload = {"query": query, "results": results}
    ledger.record("search_policy", {"query": query, "top_k": top_k}, True, payload)
    return json.dumps(payload, ensure_ascii=False)


def get_policy_clause(
    clause_id: Annotated[str, "Exact clause id, for example SPILL-2.1."],
) -> str:
    """Return one policy clause verbatim. Only clauses returned here may be cited."""
    ledger = current_ledger()
    clause = policy_index().get(clause_id)
    if clause is None:
        payload = {"clause_id": clause_id.strip().upper(), "found": False,
                   "error": "No such clause. Do not cite it."}
        ledger.record("get_policy_clause", {"clause_id": clause_id}, False, payload)
        return json.dumps(payload)
    payload = {"found": True, **clause.as_dict()}
    ledger.record("get_policy_clause", {"clause_id": clause.clause_id}, True, payload)
    return json.dumps(payload, ensure_ascii=False)


def severity_matrix(
    impact: Annotated[str, "One of: negligible, minor, serious, major."],
    likelihood: Annotated[str, "One of: rare, unlikely, likely, almost_certain."],
) -> str:
    """Look up the severity band for an impact and likelihood. This is the authoritative band."""
    ledger = current_ledger()
    key_impact = impact.strip().lower().replace(" ", "_")
    key_likelihood = likelihood.strip().lower().replace(" ", "_")
    band = SEVERITY_MATRIX.get((key_impact, key_likelihood))
    if band is None:
        payload = {
            "error": "Unknown impact or likelihood.",
            "valid_impact": list(IMPACTS),
            "valid_likelihood": list(LIKELIHOODS),
        }
        ledger.record("severity_matrix", {"impact": impact, "likelihood": likelihood}, False, payload)
        return json.dumps(payload)
    payload = {
        "impact": key_impact,
        "likelihood": key_likelihood,
        "severity": band,
        "meaning": SEVERITY_LABELS[band],
    }
    ledger.record(
        "severity_matrix", {"impact": key_impact, "likelihood": key_likelihood}, True, payload
    )
    return json.dumps(payload)


def check_clauses(
    clause_ids: Annotated[str, "Comma-separated clause ids to verify, for example 'SPILL-2.1, ESC-1.1'."],
) -> str:
    """Check that clause ids exist in the policy corpus. Anything missing is a fabrication."""
    ledger = current_ledger()
    index = policy_index()
    wanted = [c.strip().upper() for c in clause_ids.split(",") if c.strip()]
    found = [c for c in wanted if index.exists(c)]
    missing = [c for c in wanted if not index.exists(c)]
    payload = {"checked": wanted, "exists": found, "missing": missing, "all_exist": not missing}
    ledger.record("check_clauses", {"clause_ids": wanted}, True, payload)
    return json.dumps(payload)


#: Which agent gets which tools. One tool, one caller.
TOOLSETS: dict[str, list[Any]] = {
    "intake_reader": [get_incident, list_open_incidents],
    "hazard_agent": [severity_matrix],
    "policy_agent": [search_policy, get_policy_clause],
    "verifier_agent": [check_clauses],
}
