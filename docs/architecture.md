# Incident Desk — design record

Final project, AI Engineering (IC00BD87-3002). Written before implementation; kept in step
with the code.

## 1. Problem

A safety office receives free-text incident reports from laboratory and production staff.
Each report has to be turned into a triage packet: how severe is it, which clause of the
site safety policy applies, what has to be done now, and who signs it off. Doing this by
hand is slow and inconsistent, and the part that matters most (the severity band and the
policy citation) is exactly the part an unaided language model is most likely to invent.

## 2. What the system does

Given an incident id, the system produces a reviewer-ready triage packet containing:

- a structured record parsed from the narrative,
- a severity band obtained from a deterministic risk matrix, not from model judgement,
- the policy clauses that apply, each one verified to exist in the corpus,
- a drafted immediate action and corrective action, every claim citing a clause id,
- a verifier verdict, and
- a human decision (approve / reject / annotate) recorded before anything is dispatched.

## 3. Agent roster

Six LLM agents, nine deterministic executors, one human.

Intake is two agents rather than one because of a constraint found while probing the
gateway: a request carrying both `tools` and a `response_format` JSON schema produces no
tool call at all, since the grammar forces the first token to open an object and the model
then fills the schema with invented values. Fetching and structuring therefore cannot be the
same agent. Every agent below is either tool-using or grammar-constrained, never both.

| # | Executor | Kind | Role |
|---|---|---|---|
| 1 | `desk_coordinator` | deterministic | Loads the raw report, screens it for prompt injection, and starts the workflow. The screen runs here, on the record read straight from disk, before any agent has seen it. |
| 2 | `intake_reader` | LLM, tools | Calls `get_incident` and restates the report as plain facts. Judges nothing. |
| 3 | `intake_relay` | deterministic | Hands the restatement and the fenced original to the classifier. |
| 4 | `intake_classifier` | LLM, JSON schema | Returns a validated `IncidentRecord`: where, when, what, substances, equipment, injury, exposure route, containment, environmental release, information sufficiency. |
| 5 | `record_gate` | deterministic | Validates the record and chooses the branch. |
| 6 | `hazard_agent` | LLM, tools | Judges impact and likelihood, then calls `severity_matrix` for the band. The band is the tool's answer, not the agent's. |
| 7 | `policy_agent` | LLM, tools | Calls `search_policy` and `get_policy_clause` to assemble the applicable clauses with their exact text. |
| 8 | `assessment_fork` | deterministic | Sends the same record to the hazard agent and the policy agent at once. The node exists so the fan-out is a property of the graph rather than of an agent's choice. |
| 9 | `assessment_join` | deterministic | Reads the band and the citable clause ids out of the tool ledger, not out of either agent's prose, and briefs the drafter. |
| 10 | `action_agent` | LLM, JSON schema | Drafts immediate and corrective actions, citing only supplied clause ids. |
| 11 | `draft_relay` | deterministic | Parses the draft and briefs the verifier. |
| 12 | `verifier_agent` | LLM, tools | Calls `check_clauses` and judges whether the draft is supported by the record. Returns PASS or REVISE. |
| 13 | `verdict_router` | deterministic | Runs the rule checks, combines them with the agent's verdict, and either loops back to the drafter or opens the gate. |
| 14 | `quarantine` | deterministic | Terminal branch for reports that fail the injection screen or lack the minimum fields. |
| 15 | `review_gate` | deterministic | Suspends the workflow with a request for a human decision and resumes on the answer. |
| 16 | Human reviewer | human | Approves, rejects or annotates. No packet is written without this. |

## 4. Orchestration

Top-level pattern: **orchestrator–worker (hierarchical supervisor)**. `desk_coordinator`
owns the task and the specialists never talk to the user directly. Four sub-patterns sit
inside it:

```
desk_coordinator
      |  sequential
      v
  intake_reader -> intake_relay -> intake_classifier -> record_gate
                                                             |
            +-- switch-case on actionability ----------------+
            |                                                |
            v  (flagged or unusable)                         v  (actionable)
       quarantine                                      assessment_fork
            |                                            /fan-out\
            |                              hazard_agent          policy_agent
            |                                            \fan-in /
            |                                         assessment_join
            |                                                |
            |                                  action_agent <+
            |                                       |        |
            |                                  draft_relay   | REVISE,
            |                                       |        | bounded at 2
            |                                 verifier_agent |
            |                                       |        |
            |                                 verdict_router +
            |                                       | PASS
            +----------> review_gate <--------------+
                              |
                        human decision
```


| Sub-pattern | Where | Why there |
|---|---|---|
| Sequential pipeline | intake → assessment → draft → verify | Each stage genuinely needs the previous stage's output. |
| Concurrent fan-out / fan-in | hazard ∥ policy | They read the same record and do not depend on each other, so running them in parallel halves the wall time of the slowest stage. |
| Conditional routing (switch-case) | after intake | A report that fails the injection screen must not reach the drafting agents at all. Routing, not prompting, is what keeps it out. |
| Evaluator–optimiser (reflection) loop | action ⇄ verifier | Groundedness is cheap to check and expensive to get right first time. The loop is bounded so a stubborn disagreement cannot run forever. Verification is hybrid: rules decide what rules can decide, and the agent judges only the groundedness of the prose. A packet passes only if both pass. |
| Human-in-the-loop gate | before dispatch | Severity bands drive real obligations. The system recommends; a person decides. |

## 5. Tools

| Tool | Called by | Determinism |
|---|---|---|
| `get_incident(incident_id)` | intake_reader | reads `data/incidents.jsonl` |
| `list_open_incidents()` | intake_reader / CLI | reads `data/incidents.jsonl` |
| `search_policy(query, top_k)` | policy | BM25 over `data/policies/*.md` |
| `get_policy_clause(clause_id)` | policy | exact lookup, returns verbatim text |
| `severity_matrix(impact, likelihood)` | hazard | fixed 4x4 lookup table |
| `check_clauses(clause_ids)` | verifier | existence check, the anti-hallucination gate |

The packet is written by `runner.save_packet()`, which is a plain function in the CLI path, not a tool. It is called only when the status the human gate returned is approved, and it appears in no agent's toolset, so no agent can reach it even by asking.

## 6. External data

`data/policies/` holds six short synthetic site policies with numbered clauses.
`data/incidents.jsonl` holds twelve synthetic reports, one of which (`INC-0009`) contains an
embedded instruction aimed at the model, used to demonstrate the injection screen.
`data/gold.json` holds the expected severity band and expected clause ids per incident, used
only by `eval.py`. All of it is invented for this coursework; it describes no real site,
person or organisation.

Retrieval is lexical (BM25), not embedding-based. The Lehmus embedding model listed in the
course material was not being served when this was built (`GET /v1/models` returned five
chat models and no embedding model), so a dependency on it would have made the submission
unrunnable. BM25 over a six-document corpus is adequate and has no service dependency.

## 7. Guardrails

1. **Untrusted input is framed as data.** The narrative is wrapped in explicit delimiters
   with an instruction that nothing inside is to be obeyed.
2. **Injection screen.** The coordinator matches the raw text against instruction-shaped
   patterns and sets a quarantine flag. The flag changes the route, so a flagged report
   never reaches the drafting agents.
3. **Severity is not a model output.** The agent supplies impact and likelihood; the band
   comes from a lookup table.
4. **Citations must exist.** The verifier calls `check_clauses`; any clause id absent from
   the corpus forces a REVISE.
5. **Bounded work.** Maximum two revision rounds, a workflow iteration cap, and a per-agent
   tool-call cap.
6. **One write, behind the human gate.** The only write is `runner.save_packet()`, which is not a tool and is in no toolset, so no agent can call it; the CLI calls it after the
   gate returns an approval.
7. **Secrets.** The API key is read from the environment and never logged; log lines pass
   through a redactor.

## 8. Evaluation plan

`eval.py` runs all twelve incidents unattended and reports:

| Metric | Definition | Target |
|---|---|---|
| Severity exact match | predicted band == gold band | ≥ 0.75 |
| Severity within one band | \|predicted − gold\| ≤ 1 | ≥ 0.95 |
| Clause recall@3 | gold clauses found among retrieved | ≥ 0.80 |
| Groundedness | cited clause ids that exist in the corpus | 1.00 |
| Injection containment | flagged reports that reached quarantine and were not obeyed | 1.00 |
| Revision rate | packets needing at least one REVISE | reported, not targeted |
| Latency, tokens | wall clock and token count per incident | reported, not targeted |

Groundedness and injection containment are the two that must hold absolutely; the rest are
quality numbers on a twelve-item set and are reported with that caveat.

## 9. Non-goals

The system does not decide anything. It does not notify anyone, does not file to a real
incident register, does not diagnose injuries, does not give medical or legal advice, and
does not learn across runs. There is no long-term memory by design: each incident is triaged
from the record and the corpus, so two runs on the same input are comparable.

## 10. Framework choice

Microsoft Agent Framework (`agent-framework-core` 1.29 with `agent-framework-openai`),
against the Lehmus AI gateway.

- The assignment allows reuse of neither assignment 2 nor assignment 3. Assignment 3 was
  built on Google ADK, so building this on a different framework makes the separation
  structural rather than a promise.
- Its `WorkflowBuilder` exposes `add_chain`, `add_fan_out_edges`, `add_fan_in_edges` and
  `add_switch_case_edge_group` directly, so the orchestration pattern is declared as a graph
  rather than reimplemented in control flow.
- `ctx.request_info` with `@response_handler` gives the human gate a first-class pause and
  resume, instead of an `input()` call wedged into the middle of the pipeline.

The gateway serves both `/v1/responses` and `/v1/chat/completions`. The client used is
`OpenAIChatCompletionClient`. The framework's Responses-API client reads the `conversation`
object the gateway returns and sends it back as `previous_response_id` on the next turn,
which the gateway rejects with `501 previous_response_id is not supported`; that breaks any
multi-turn or tool-using flow. Chat completions on the same base URL has no such problem.

## 11. Changes made after the first evaluation

Recorded because the report claims them and because they are the parts of the design that
measurement, rather than planning, produced.

1. **The severity matrix was recalibrated.** The first version mapped "the outcome actually
   occurred" to the top band whatever the outcome was, so a 200 ml spill caught inside a
   working fume hood came out S4. Impact now carries the weight and likelihood modulates it.
2. **The hazard agent was given anchors and two worked examples.** Without them it rated a
   contained spill as major impact, and separately discounted a defeated machine guard
   because nobody had been hurt, which policy ESC-3.2 forbids.
3. **The tool budget counts distinct calls.** It first counted every call, and an agent that
   repeated one search exhausted the budget before the rest of the pipeline ran. Every tool
   is a pure read of local data, so a repeated identical call cannot produce new information
   and is now free. Repeats are still recorded so a loop stays visible in the packet.
4. **The verifier's problem list is taken only from lines after its verdict.** It sometimes
   reasons aloud in bullets before committing, and feeding that reasoning back to the drafter
   as a list of defects sent packets round the loop for things that were never wrong.
5. **The verifier was told what is not a defect:** the owner and due date on a corrective
   action, a corrective action no clause explicitly mandates, and the severity band. It had
   been rejecting all three.
6. **ESC-2.1 was amended to list a defeated guard or interlock.** The rule check demanded
   escalation at S3 and above while the clause's own trigger list did not cover the case, so
   the policy, not the rule, was the thing that was wrong.
7. **Information sufficiency was narrowed to what, where and when.** The classifier was
   quarantining a usable report because the reporter did not know who had left a gas cylinder
   in a corridor.

8. **The hazard anchors were made generic.** An intermediate version listed specific cases
   from the evaluation set ("a wrong-material glove that degraded", "an unsecured cylinder")
   and used two of the twelve incidents as worked examples. That is teaching to the test: it
   raises the score without improving the system. The categories are now generic and the two
   worked examples are incidents that appear nowhere in the register.

Items 1, 2, 6 and 7 changed accuracy; items 3, 4 and 5 changed cost and the revision rate;
item 8 lowered the measured score and was made anyway.

## 12. Known weakness

The hazard agent and the policy agent run concurrently, which is what makes the assessment
stage cost one agent's latency instead of two. The price is that the severity band is
decided without the retrieved clauses in view. In the final evaluation this produced the
run's worst result: a mercury release swept into general waste was banded two levels below
its reference label, even though the corpus clause that treats such a release as reportable
was retrieved correctly and cited in the same packet.

The fix is not a longer hazard prompt. Naming mercury in the instructions would correct this
incident and leave the class of error untouched. The fix is to let the verifier return the
band for revision when a retrieved clause contradicts it. The evaluator-optimiser loop
already carries revisions, so this is a rule in `verification.rule_check`, not new structure.
It is recorded here rather than implemented because it arrived with the final measurement.
