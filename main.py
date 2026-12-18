"""Incident Desk command line entry point.

    uv run python main.py --list
    uv run python main.py --incident INC-0002
    uv run python main.py --incident INC-0009            # the quarantine demonstration
    uv run python main.py --incident INC-0001 --auto-approve
    uv run python main.py --all --auto-approve

With no flags the desk triages INC-0002 and asks you to approve the packet.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from pathlib import Path

from incident_desk.config import RUNS_DIR, Settings, load_settings
from incident_desk.runner import save_packet, triage
from incident_desk.schemas import ReviewDecision
from incident_desk.tools import load_incidents
from incident_desk.verification import render_packet

BANNER = "Incident Desk - multi-agent safety incident triage"


def _fix_console() -> None:
    """Windows consoles default to a codepage that cannot print every character we emit."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):  # best effort; a non-UTF-8 console is survivable
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def ask_human(request: dict[str, object]) -> ReviewDecision:
    """The human-in-the-loop gate, at the terminal.

    The reviewer sees the whole packet, including the injection screen and any unresolved
    verifier problems, before choosing. Anything other than a clear approval is a rejection.
    """
    print("\n" + "=" * 78)
    print(request.get("rendered", ""))
    print("=" * 78)
    print("\n[a] approve   [n] approve with a note   [r] reject")
    try:
        choice = input("Your decision: ").strip().lower()
    except EOFError:
        print("No input available; recording a rejection.")
        return ReviewDecision(decision="reject", note="no reviewer input available", reviewer="operator")

    if choice.startswith("a"):
        return ReviewDecision(decision="approve", note="", reviewer="operator")
    if choice.startswith("n"):
        note = input("Note for the file: ").strip()
        return ReviewDecision(decision="annotate", note=note, reviewer="operator")
    reason = input("Reason for rejection: ").strip()
    return ReviewDecision(decision="reject", note=reason, reviewer="operator")


async def run_one(
    incident_id: str, settings: Settings, *, auto_approve: bool, save: bool
) -> dict[str, object]:
    print(f"\n--- triaging {incident_id} ---")
    packet = await triage(
        incident_id,
        settings,
        auto_approve=auto_approve,
        decide=None if auto_approve else ask_human,
    )
    print()
    print(render_packet(packet))
    print(f"\nstatus: {packet.get('status')}   decision: {(packet.get('human_decision') or {}).get('decision')}")
    if save and packet.get("status") in {"approved", "approved_with_notes"}:
        path = save_packet(packet, settings)
        print(f"written to {path}")
    return packet


async def main_async(args: argparse.Namespace) -> int:
    settings = load_settings()

    if args.list:
        incidents = load_incidents()
        print(BANNER)
        print(f"\n{len(incidents)} incidents in the register:\n")
        for key, value in sorted(incidents.items()):
            narrative = " ".join(value["narrative"].split())
            print(f"  {key}  {value['area'] or '(area not stated)':<22} {narrative[:70]}...")
        return 0

    print(BANNER)
    print(f"model: {settings.model}   endpoint: {settings.base_url}")

    ids = sorted(load_incidents()) if args.all else [args.incident]
    packets = [
        await run_one(i, settings, auto_approve=args.auto_approve, save=not args.no_save) for i in ids
    ]

    if len(packets) > 1:
        print("\n" + "=" * 78)
        print(f"{'incident':<12}{'status':<28}{'severity':<10}{'tools':<7}{'s':<7}")
        for p in packets:
            print(
                f"{p['incident_id']:<12}{str(p.get('status')):<28}{str(p.get('severity')):<10}"
                f"{p.get('metrics', {}).get('tool_calls', 0):<7}{p.get('metrics', {}).get('elapsed_s', 0):<7}"
            )

    if args.json_out:
        args.json_out.write_text(json.dumps(packets, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\npackets written to {args.json_out}")

    return 0 if all(p.get("status") != "failed" for p in packets) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=BANNER)
    parser.add_argument("--incident", default="INC-0002", help="Incident id to triage (default: INC-0002).")
    parser.add_argument("--all", action="store_true", help="Triage every incident in the register.")
    parser.add_argument("--list", action="store_true", help="List the register and exit.")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the human gate and record the approval as automatic. For unattended runs.",
    )
    parser.add_argument("--no-save", action="store_true", help=f"Do not write packets to {RUNS_DIR.name}/.")
    parser.add_argument("--json-out", type=Path, help="Write all packets to one JSON file.")
    return parser


def main() -> int:
    _fix_console()
    args = build_parser().parse_args()
    try:
        return asyncio.run(main_async(args))
    except RuntimeError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
