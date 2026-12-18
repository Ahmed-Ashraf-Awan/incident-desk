"""Typed contracts between the agents.

Two of the agents are grammar constrained: `IncidentRecord` and `ActionDraft` are handed to
the gateway as a JSON schema, so the model physically cannot emit anything else. Every field
is required and no field has a default, because strict JSON-schema mode on the gateway
rejects optional properties.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["S1", "S2", "S3", "S4"]
Impact = Literal["negligible", "minor", "serious", "major"]
Likelihood = Literal["rare", "unlikely", "likely", "almost_certain"]
ExposureRoute = Literal["none", "eye", "skin", "inhalation", "ingestion", "unknown"]
Containment = Literal["contained", "uncontained", "unknown"]

SEVERITY_ORDER: dict[str, int] = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}


class IncidentRecord(BaseModel):
    """The narrative turned into fields. Produced under a JSON schema constraint."""

    incident_id: str = Field(description="The incident id exactly as given, e.g. INC-0001.")
    occurred_where: str = Field(description="Site and area. Empty string if the report does not say.")
    occurred_when: str = Field(description="When it happened. Empty string if the report does not say.")
    what_happened: str = Field(description="One factual sentence. No advice, no severity judgement.")
    substances: list[str] = Field(description="Substances named in the report. Empty list if none.")
    equipment: list[str] = Field(description="Equipment named in the report. Empty list if none.")
    injury: bool = Field(description="True only if a person was hurt or reported symptoms.")
    injury_detail: str = Field(description="What was reported. Empty string if nobody was hurt.")
    exposure_route: ExposureRoute = Field(description="How a person was exposed, if at all.")
    containment: Containment = Field(description="Whether the release stayed inside engineered containment.")
    environmental_release: bool = Field(description="True if anything reached a drain, sink, soil or outside air.")
    information_sufficient: bool = Field(
        description="False if the report does not state what happened, where, and roughly when."
    )
    missing_information: list[str] = Field(
        description="What a triage officer would have to ask for. Empty list if nothing."
    )


class CorrectiveAction(BaseModel):
    """One corrective action. Policy ESC-4.1 requires a named owner and a due date."""

    action: str = Field(description="What will be done, in the imperative.")
    owner_role: str = Field(description="A single named role, e.g. 'area supervisor'. Never 'the team'.")
    due_within_days: int = Field(description="Working days from today. Must be 1 or more.")


class ActionDraft(BaseModel):
    """The drafting agent's packet. Produced under a JSON schema constraint."""

    summary: str = Field(description="Two sentences a safety officer can read at a glance.")
    immediate_actions: list[str] = Field(description="What must happen now, before any investigation.")
    corrective_actions: list[CorrectiveAction] = Field(description="At least one, each with an owner and a due date.")
    notifications: list[str] = Field(description="Who must be told, and within what time, per the cited clauses.")
    cited_clauses: list[str] = Field(
        description="Clause ids supporting the above, e.g. ['SPILL-2.1']. Only ids supplied to you."
    )


class HazardAssessment(BaseModel):
    """Impact and likelihood come from the agent; the band comes from the matrix tool."""

    impact: Impact
    likelihood: Likelihood
    severity: Severity
    rationale: str


class PolicyFinding(BaseModel):
    """A clause the policy agent actually fetched, with its verbatim text."""

    clause_id: str
    title: str
    text: str


class Verdict(BaseModel):
    """Combined verifier result: deterministic checks plus the model's groundedness read."""

    verdict: Literal["PASS", "REVISE"]
    rule_problems: list[str]
    model_problems: list[str]
    model_verdict: Literal["PASS", "REVISE", "UNPARSED"]

    @property
    def problems(self) -> list[str]:
        return [*self.rule_problems, *self.model_problems]


class ReviewDecision(BaseModel):
    """What the human reviewer sends back through the human-in-the-loop gate."""

    decision: Literal["approve", "reject", "annotate"]
    note: str = ""
    reviewer: str = "operator"
