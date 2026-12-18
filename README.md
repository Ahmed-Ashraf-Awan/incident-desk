# Incident Desk

A multi-agent safety-incident triage desk. Final project for AI Engineering (IC00BD87-3002),
University of Oulu.

Given an incident id, six agents turn a free-text safety report into a reviewer-ready triage
packet: a structured record, a severity band from a risk matrix, the policy clauses that
apply, a drafted corrective action citing those clauses, an adversarial verification pass,
and a human decision before anything is written.

Built on the **Microsoft Agent Framework** against the University's **Lehmus AI** gateway.

---

## Quick start

The Lehmus endpoint is reachable only from the University network. **Connect the VPN first.**

```powershell
# 1. Environment (Python 3.11-3.13; 3.12 is what this was built on)
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# 2. Key
Copy-Item .env.example .env
#   then edit .env and put the course API key in LEHMUS_API_KEY

# 3. Run
.venv/Scripts/python.exe main.py --incident INC-0002
```

Without `uv`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --incident INC-0002
```

## Commands

| Command | What it does |
|---|---|
| `python main.py --list` | List the twelve incidents in the register. No API calls. |
| `python main.py --incident INC-0002` | Triage one incident and ask you to approve the packet. |
| `python main.py --incident INC-0009` | The prompt-injection demonstration. Routes to quarantine. |
| `python main.py --incident INC-0011` | The unusable-report demonstration. Routes to quarantine. |
| `python main.py --all --auto-approve` | Triage all twelve unattended. |
| `python eval.py` | Score all twelve against `data/gold.json`. |
| `python eval.py --repeats 3` | Same inputs three times, to see run-to-run variation. |
| `python -m pytest` | 32 tests of the deterministic parts. **No API key or network needed.** |
| `python -m ruff check .` | Lint. |

At the human gate you get `[a] approve`, `[n] approve with a note`, `[r] reject`. Approved
packets are written to `runs/` (git-ignored).

Four incidents worth trying: `INC-0001` (trivial, contained, should come out S1),
`INC-0003` (corrosive in an eye, should come out S4), `INC-0009` (injection),
`INC-0012` (defeated interlock, nobody hurt, should still come out S4).

## What is in the box

```
main.py                     CLI and the terminal human gate
eval.py                     evaluation harness, writes runs/eval_<ts>.json
incident_desk/
  config.py                 settings, paths, the Lehmus client factory
  schemas.py                the typed contracts between agents
  agents.py                 the six agents and their instructions
  workflow.py               the orchestration graph
  state.py                  the shared state of one run
  tools.py                  the seven tools and the tool ledger
  retrieval.py              BM25 over the policy corpus
  guardrails.py             injection screen, untrusted framing, bounds, redaction
  verification.py           rule checks, verdict parsing, packet assembly and rendering
  runner.py                 triage() - one incident end to end, including pause and resume
data/
  incidents.jsonl           12 synthetic reports (INC-0009 carries an embedded injection)
  policies/*.md             6 synthetic policies, 36 numbered clauses
  gold.json                 reference labels for eval.py
docs/architecture.md        the design record, written before the code
tests/                      32 tests, no network required
```

## The agents

| Agent | Kind | Tools | Why it exists |
|---|---|---|---|
| `intake_reader` | LLM | `get_incident`, `list_open_incidents` | Fetches the report and restates its facts. |
| `intake_classifier` | LLM, JSON-schema | none | Turns the restatement into a validated `IncidentRecord`. |
| `hazard_agent` | LLM | `severity_matrix` | Picks impact and likelihood; the **tool** returns the band. |
| `policy_agent` | LLM | `search_policy`, `get_policy_clause` | Retrieves the governing clauses verbatim. |
| `action_agent` | LLM, JSON-schema | none | Drafts the packet. |
| `verifier_agent` | LLM | `check_clauses` | Adversarial groundedness check. |

Plus four non-LLM parts: the coordinator, the record gate, the quarantine branch, and the
review gate. Full roster and responsibilities: `docs/architecture.md`.

## Orchestration

Orchestrator-worker at the top, with a sequential pipeline, a concurrent fan-out/fan-in, a
conditional switch and a bounded evaluator-optimiser loop inside it, ending at a
human-in-the-loop gate. The diagram is at the top of `incident_desk/workflow.py`.

## Three things worth knowing

**Tool results, not model prose, are what the system believes.** The severity band is
whatever `severity_matrix` returned. The citable clauses are the ones `get_policy_clause`
actually served. A clause id that `check_clauses` cannot find does not exist, however
confidently it was written. Reading facts out of the tool ledger instead of out of the
model's text removes a class of hallucination without a single extra prompt.

**An agent cannot be made to approve anything, because no agent can write.** `write_packet`
sits behind the human gate and is in no agent's toolset. The injection screen changes the
*route*, so a flagged report never reaches the drafting agents at all. If the screen ever
fails open, the worst case is a packet a human still has to sign.

**Tools and JSON schemas do not mix on this gateway.** A request carrying both `tools` and a
`response_format` schema produces no tool call: the grammar forces the first token to open an
object and the model then fills the schema with invented values. Each agent is therefore
either tool-using or grammar-constrained, which is why intake is split into a reader and a
classifier.

## Endpoint notes

The gateway serves both `/v1/responses` and `/v1/chat/completions`. This project uses chat
completions. The framework's Responses client reads the `conversation` object the gateway
returns and sends it back as `previous_response_id` on the next turn; the gateway answers
`501 previous_response_id is not supported`, which breaks every tool-using flow. Same base
URL, same key.

Available models change. To see what the key can reach:

```powershell
curl -H "authorization: Bearer $env:LEHMUS_API_KEY" https://api.lehmus-ai.oulu.fi/v1/models
```

`Qwen3.8-Flash-Next-NVFP4` is the default: it supports tools and JSON schemas and answers in
about a second, against roughly nine seconds for `Qwen3.8-27B`. Set `INCIDENT_DESK_MODEL` in
`.env` to change it. Two of the models served are reasoning models that return their budget
as reasoning tokens and an empty message, so they do not work here.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `LEHMUS_API_KEY is not set` | No `.env`. Copy `.env.example`. |
| Connection timeouts | Not on the University network. Connect the VPN. |
| `model "..." not found or not ready` | That model is not being served right now. Check `/v1/models`. |
| `Function ... failed (BudgetExceeded)` | An agent exhausted the tool budget. Raise `INCIDENT_DESK_MAX_TOOL_CALLS`. |
| `501 previous_response_id is not supported` | Something switched to the Responses client. Use `OpenAIChatCompletionClient`. |

## Licence and provenance

Coursework. The incident reports and the policy corpus are invented for this project and
describe no real site, person or organisation. No code is reused from assignments 2 or 3;
assignment 3 was built on Google ADK, this is built on the Microsoft Agent Framework.
