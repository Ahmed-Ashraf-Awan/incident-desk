"""Paths, settings and the model client factory.

Everything that varies between machines lives here, so no other module reads the
environment. The API key is read once and never written to a log or a packet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:  # import cost only paid by type checkers
    from agent_framework.openai import OpenAIChatCompletionClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
POLICY_DIR = DATA_DIR / "policies"
INCIDENTS_FILE = DATA_DIR / "incidents.jsonl"
GOLD_FILE = DATA_DIR / "gold.json"
RUNS_DIR = PROJECT_ROOT / "runs"

DEFAULT_BASE_URL = "https://api.lehmus-ai.oulu.fi/v1"
DEFAULT_MODEL = "Qwen3.8-Flash-Next-NVFP4"

_MISSING_KEY_HELP = (
    "LEHMUS_API_KEY is not set.\n"
    "Copy .env.example to .env and put the course API key in it, or export the variable:\n"
    '    $env:LEHMUS_API_KEY = "cm_api_..."   (PowerShell)\n'
    "The endpoint is only reachable from the University network, so connect the VPN first."
)


@dataclass(frozen=True)
class Settings:
    """Run configuration. Frozen so no agent can mutate its own limits."""

    api_key: str
    base_url: str
    model: str
    temperature: float
    seed: int
    max_revisions: int
    max_tool_calls: int

    @property
    def redactions(self) -> tuple[str, ...]:
        """Literal strings that must never appear in logs or packets."""
        return (self.api_key,)


def load_settings() -> Settings:
    """Read settings from .env / the environment.

    Raises:
        RuntimeError: if the API key is absent, with instructions rather than a traceback.

    """
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("LEHMUS_API_KEY", "").strip()
    if not key:
        raise RuntimeError(_MISSING_KEY_HELP)
    return Settings(
        api_key=key,
        base_url=os.getenv("LEHMUS_BASE_URL", DEFAULT_BASE_URL).strip(),
        model=os.getenv("INCIDENT_DESK_MODEL", DEFAULT_MODEL).strip(),
        # Low but non-zero: the drafting agent needs some freedom, the classifiers do not.
        temperature=float(os.getenv("INCIDENT_DESK_TEMPERATURE", "0.1")),
        seed=int(os.getenv("INCIDENT_DESK_SEED", "7")),
        max_revisions=int(os.getenv("INCIDENT_DESK_MAX_REVISIONS", "2")),
        max_tool_calls=int(os.getenv("INCIDENT_DESK_MAX_TOOL_CALLS", "40")),
    )


def make_client(settings: Settings) -> OpenAIChatCompletionClient:
    """Build the chat client for the Lehmus gateway.

    Chat Completions rather than Responses on purpose. The gateway serves both, but the
    framework's Responses client echoes the gateway's ``conversation`` object back as
    ``previous_response_id`` on the second turn, and the gateway answers
    ``501 previous_response_id is not supported``. That breaks every tool-using flow, so
    the whole desk runs on ``/v1/chat/completions`` against the same base URL and key.
    """
    from agent_framework.openai import OpenAIChatCompletionClient

    return OpenAIChatCompletionClient(
        settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
    )
