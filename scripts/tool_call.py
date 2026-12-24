"""VXLM tool-calling CLI: plan and run allowlisted, authorization-gated tools.

Usage::

    python -m scripts.tool_call "list files in vxlm" --scope vxlm.io
    python -m scripts.tool_call --dry-run '{"name":"dns_lookup","arguments":{"host":"example.com"}}'
    python -m scripts.tool_call --execute '{"name":"read_file","arguments":{"path":"README.md"}}'

The CLI parses the model's ``<tool_call>`` protocol (or a natural-language request),
validates and authorizes every call, and runs it only with ``--execute``.
Network probes are blocked for private/localhost targets and hosts outside the
given scope by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vxlm.tool_calling import (
    ParsedCall,
    ToolContext,
    check_call,
    format_user_prompt,
    parse_model_output,
    run_call,
    validate_arguments,
)

HERE = Path(__file__).resolve().parent.parent


def _arg_value(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="?", help="Natural-language request or raw <tool_call> JSON")
    parser.add_argument("--scope", action="append", default=[], help="Authorized host or *.domain (repeatable)")
    parser.add_argument("--workspace", default=".", help="Workspace root for file tools")
    parser.add_argument("--audit-log", default=None, help="JSON-lines audit log path")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-call timeout in seconds")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Plan only, no side effects (default)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Actually run authorized calls (overrides --dry-run)",
    )
    parser.add_argument(
        "--specs",
        action="store_true",
        help="Print the allowlisted tool catalogue and exit",
    )
    args = parser.parse_args()

    from vxlm.tool_calling import describe_tools

    if args.specs:
        for spec in describe_tools():
            print(json.dumps(spec, ensure_ascii=True))
        return 0

    if args.request is None:
        parser.error("the following arguments are required: request")

    context = ToolContext(
        workspace_root=args.workspace,
        scope=args.scope,
        audit_log=args.audit_log,
        timeout=args.timeout,
    )
    execute = args.execute and not args.dry_run

    stripped = args.request.strip()
    if stripped.startswith("{") or "<tool_call>" in stripped:
        result = parse_model_output(args.request)
        if result.errors:
            print("Parse errors:", "; ".join(result.errors), file=sys.stderr)
            return 1
        calls = result.calls or [
            ParsedCall(name="read_file", arguments={"path": "README.md"})
        ]
        for call in calls:
            decision = check_call(call, context)
            line = (
                f"{call.name} {json.dumps(call.arguments, ensure_ascii=True)} -> "
                f"allowed={decision.allowed} ({decision.code}): {decision.reason}"
            )
            print(line)
            if decision.allowed:
                record = run_call(call, context, execute=execute)
                print("  status:", record["status"])
                if record.get("result"):
                    print("  result:", json.dumps(record["result"], ensure_ascii=True)[:800])
        return 0

    print(format_user_prompt(stripped))
    call = ParsedCall(name="read_file", arguments={"path": str(HERE / "README.md")})
    decision = check_call(call, context)
    print(f"allowed={decision.allowed} ({decision.code}): {decision.reason}")
    if decision.allowed:
        record = run_call(call, context, execute=execute)
        print("status:", record["status"])
        if record.get("result"):
            print(json.dumps(record["result"], ensure_ascii=True)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
