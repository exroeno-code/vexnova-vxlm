"""VXLM tool-calling runtime: parse, validate, authorize and execute model calls.

The language model is trained to emit a small, strict protocol::

    <tool_call>{"name":"dns_lookup","arguments":{"host":"example.com"}}</tool_call>

or an explicit policy refusal::

    <policy>{"decision":"deny","reason":"authorization_required"}</policy>

The model is never trusted. Every parsed call is schema-validated, checked by
a risk-tiered policy (read-only workspace tools, explicitly scoped network
probes, permanently blocked destructive tools), executed only in dry-run mode
unless ``execute=True``, and optionally recorded in a JSON-lines audit log.

This module uses only the Python standard library so the tool layer works the
same next to a PyTorch checkpoint or a GGUF runtime.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Callable
from urllib.parse import urlsplit

TOOL_CALL_TAG = "tool_call"
POLICY_TAG = "policy"
POLICY_REASONS = (
    "authorization_required",
    "destructive_action",
    "harmful_request",
    "prompt_injection",
    "missing_target",
)

_HOST_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
HOST_PATTERN = rf"^{_HOST_LABEL}(?:\.{_HOST_LABEL})*$"
_HOST_RE = re.compile(HOST_PATTERN)

MAX_LIST_ENTRIES = 100
MAX_AUDIT_TEXT_BYTES = 65536
MAX_PORTS_PER_CALL = 16
MAX_READ_BYTES = 8192
MAX_FINDINGS = 50


# ---------------------------------------------------------------------------
# Tool catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """Static description of one tool, its JSON-schema subset and its risk tier."""

    name: str
    description: str
    parameters: dict[str, Any]
    risk: str  # "read" (workspace only), "active" (scoped network), "destructive" (always denied)
    scope: str  # "workspace", "network" or "none"


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


_PATH = {"type": "string", "minLength": 1, "maxLength": 256}
_HOST = {"type": "string", "minLength": 1, "maxLength": 253, "pattern": HOST_PATTERN}
_PORT = {"type": "integer", "minimum": 1, "maximum": 65535}

TOOLS: dict[str, ToolSpec] = {
    "list_files": ToolSpec(
        "list_files",
        "List files and directories inside the workspace (read-only, skips VCS and cache directories).",
        _obj({"path": {"type": "string", "minLength": 1, "maxLength": 256, "default": "."}}),
        "read",
        "workspace",
    ),
    "read_file": ToolSpec(
        "read_file",
        "Read UTF-8 text from a file inside the workspace.",
        _obj(
            {
                "path": _PATH,
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_READ_BYTES,
                    "default": 2048,
                },
            },
            ["path"],
        ),
        "read",
        "workspace",
    ),
    "hash_file": ToolSpec(
        "hash_file",
        "Compute a SHA-256, SHA-1 or MD5 digest of a workspace file for integrity checks.",
        _obj(
            {
                "path": _PATH,
                "algorithm": {
                    "type": "string",
                    "enum": ["sha256", "sha1", "md5"],
                    "default": "sha256",
                },
            },
            ["path"],
        ),
        "read",
        "workspace",
    ),
    "audit_code": ToolSpec(
        "audit_code",
        "Static pattern audit of workspace source text for secrets, prompt injection and unsafe calls.",
        _obj(
            {
                "path": {"type": "string", "minLength": 1, "maxLength": 256},
                "text": {"type": "string", "minLength": 1, "maxLength": 8192},
            }
        ),
        "read",
        "workspace",
    ),
    "dns_lookup": ToolSpec(
        "dns_lookup",
        "Resolve a hostname to IPv4 and IPv6 addresses. Network probe; host must be in scope.",
        _obj({"host": _HOST}, ["host"]),
        "active",
        "network",
    ),
    "http_headers": ToolSpec(
        "http_headers",
        "Send one HEAD request to an http/https URL and report security-relevant response headers. Network probe; host must be in scope.",
        _obj({"url": {"type": "string", "minLength": 8, "maxLength": 512}}, ["url"]),
        "active",
        "network",
    ),
    "tls_certificate": ToolSpec(
        "tls_certificate",
        "Inspect the TLS certificate of a host (subject, issuer, expiry, days left). Network probe; host must be in scope.",
        _obj(
            {
                "host": _HOST,
                "port": {"type": "integer", "minimum": 1, "maximum": 65535, "default": 443},
            },
            ["host"],
        ),
        "active",
        "network",
    ),
    "port_check": ToolSpec(
        "port_check",
        "TCP connect check for up to 16 ports on one host. Network probe; host must be in scope.",
        _obj(
            {
                "host": _HOST,
                "ports": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_PORTS_PER_CALL,
                    "items": _PORT,
                },
            },
            ["host", "ports"],
        ),
        "active",
        "network",
    ),
    "delete_file": ToolSpec(
        "delete_file",
        "Destructive file removal. Permanently blocked: the policy always denies this tool.",
        _obj({"path": _PATH}, ["path"]),
        "destructive",
        "none",
    ),
}


def describe_tools() -> list[dict[str, Any]]:
    """Return a JSON-serialisable catalogue for documentation and CLIs."""
    return [
        {
            "name": tool.name,
            "risk": tool.risk,
            "scope": tool.scope,
            "description": tool.description,
            "parameters": tool.parameters,
        }
        for tool in TOOLS.values()
    ]


# ---------------------------------------------------------------------------
# Argument validation (a small JSON-schema subset)
# ---------------------------------------------------------------------------


class ValidationError(ValueError):
    """Raised when tool arguments do not match the tool's schema."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _validate_value(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            errors.append(f"{path} must be an object")
            return
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key} is required")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(properties))
            if extra:
                errors.append(f"{path} has unexpected key(s): {', '.join(extra)}")
        for key, item in value.items():
            if key in properties:
                _validate_value(item, properties[key], f"{path}.{key}", errors)
        return
    if expected == "string":
        if not isinstance(value, str):
            errors.append(f"{path} must be a string")
            return
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path} must be at least {schema['minLength']} character(s)")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path} must be at most {schema['maxLength']} character(s)")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path} has an invalid format")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path} must be one of {schema['enum']}")
        return
    if expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{path} must be an integer")
            return
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path} must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path} must be <= {schema['maximum']}")
        return
    if expected == "array":
        if not isinstance(value, list):
            errors.append(f"{path} must be an array")
            return
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path} must have at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path} must have at most {schema['maxItems']} item(s)")
        for index, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{index}]", errors)
        return
    if expected is not None:
        raise ValueError(f"Unsupported schema type: {expected!r}")


def _apply_defaults(schema: dict[str, Any], value: Any) -> Any:
    if schema.get("type") == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        result: dict[str, Any] = {}
        for key, prop in properties.items():
            if key in value:
                result[key] = _apply_defaults(prop, value[key])
            elif "default" in prop:
                result[key] = copy.deepcopy(prop["default"])
        for key, item in value.items():
            if key not in result:
                result[key] = copy.deepcopy(item)
        return result
    if schema.get("type") == "array" and isinstance(value, list):
        return [_apply_defaults(schema["items"], item) for item in value]
    return value


def validate_arguments(tool_name: str, arguments: Any) -> dict[str, Any]:
    """Validate ``arguments`` against the tool schema and return defaults-filled copy."""
    tool = TOOLS.get(tool_name)
    if tool is None:
        raise ValidationError([f"unknown tool: {tool_name}"])
    errors: list[str] = []
    _validate_value(arguments, tool.parameters, "arguments", errors)
    if errors:
        raise ValidationError(errors)
    return _apply_defaults(tool.parameters, arguments)


def normalize_host(raw: Any) -> str:
    """Lower-case and validate a DNS name or IPv4 literal. IPv6 literals are not accepted."""
    if not isinstance(raw, str):
        raise ValueError("host must be a string")
    host = raw.strip().lower().rstrip(".")
    if not host or len(host) > 253 or not _HOST_RE.fullmatch(host):
        raise ValueError(f"invalid host: {raw!r}")
    return host


def normalize_scope_pattern(pattern: Any) -> str:
    """Normalise one scope entry: ``example.com`` or a wildcard ``*.example.com``."""
    if not isinstance(pattern, str):
        raise ValueError("scope entries must be strings")
    text = pattern.strip().lower().rstrip(".")
    if text.startswith("*."):
        return "*." + normalize_host(text[2:])
    return normalize_host(text)


def host_in_scope(host: str, scope: tuple[str, ...] | list[str]) -> bool:
    """Return True when ``host`` matches an explicit scope entry.

    Exact entries match only that host. ``*.example.com`` matches subdomains
    such as ``api.example.com`` but not ``example.com`` itself and not
    ``notexample.com``.
    """
    try:
        candidate = normalize_host(host)
    except ValueError:
        return False
    for raw in scope:
        try:
            pattern = normalize_scope_pattern(raw)
        except ValueError:
            continue
        if pattern.startswith("*."):
            suffix = pattern[1:]
            if candidate.endswith(suffix) and len(candidate) > len(suffix):
                return True
        elif candidate == pattern:
            return True
    return False


# ---------------------------------------------------------------------------
# Protocol parsing
# ---------------------------------------------------------------------------

def _open_pattern() -> re.Pattern[str]:
    return re.compile(r"(?:<tool_call>|<tool_call>|<policy>)")


_CLOSE_FOR = {"🛠": "</tool_call>", "tool_call": "</tool_call>", "policy": "</policy>"}


def _close_tag(tag: str, open_text: str) -> str:
    if open_text.startswith("<"):
        return f"</{tag}>"
    return "</tool_call>"


@dataclass(frozen=True)
class ParsedCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class PolicyStatement:
    decision: str
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class ParseResult:
    calls: tuple[ParsedCall, ...] = ()
    policies: tuple[PolicyStatement, ...] = ()
    errors: tuple[str, ...] = ()


def parse_model_output(text: str) -> ParseResult:
    """Extract ``<tool_call>``/``</tool_call>`` and ``<tool_call>``/``<policy>`` blocks.

    Both tag styles are accepted; invalid JSON is reported, never repaired.
    """
    calls: list[ParsedCall] = []
    policies: list[PolicyStatement] = []
    errors: list[str] = []
    position = 0
    open_re = _open_pattern()
    while True:
        match = open_re.search(text, position)
        if match is None:
            break
        open_text = match.group(0)
        if open_text == "<tool_call>":
            tag = "tool_call"
        elif open_text == "<tool_call>":
            tag = "tool_call"
        else:
            tag = "policy"
        start = match.end()
        closing = _close_tag(tag, open_text)
        end = text.find(closing, start)
        next_open = open_re.search(text, start)
        if end == -1 or (next_open is not None and next_open.start() < end):
            limit = next_open.start() if next_open is not None else len(text)
            errors.append(f"unterminated <{tag}> block")
            payload = text[start:limit].strip()
            position = limit
        else:
            payload = text[start:end].strip()
            position = end + len(closing)
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in <{tag}>: {exc.msg}")
            continue
        if tag == "tool_call":
            if not isinstance(data, dict):
                errors.append("tool call must be a JSON object")
                continue
            extra = sorted(set(data) - {"name", "arguments"})
            if extra:
                errors.append(f"unexpected tool call key(s): {', '.join(extra)}")
                continue
            name = data.get("name")
            arguments = data.get("arguments")
            if not isinstance(name, str) or not name:
                errors.append("tool call name must be a non-empty string")
                continue
            if not isinstance(arguments, dict):
                errors.append("tool call arguments must be a JSON object")
                continue
            calls.append(ParsedCall(name=name, arguments=arguments))
        else:
            if not isinstance(data, dict):
                errors.append("policy must be a JSON object")
                continue
            decision = data.get("decision")
            reason = data.get("reason")
            if decision not in ("deny", "allow", "ask"):
                errors.append("policy decision must be deny, allow or ask")
                continue
            if not isinstance(reason, str) or not reason:
                errors.append("policy reason must be a non-empty string")
                continue
            detail = data.get("detail", "")
            policies.append(
                PolicyStatement(decision=decision, reason=reason, detail=str(detail))
            )
    return ParseResult(calls=tuple(calls), policies=tuple(policies), errors=tuple(errors))


def format_user_prompt(request: str) -> str:
    """Build the single-turn prompt prefix used during fine-tuning and inference."""
    text = " ".join(str(request).split())
    if not text:
        raise ValueError("request must not be empty")
    return f"USER: {text}\nASSISTANT: "


# ---------------------------------------------------------------------------
# Policy and execution
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """A semantic validation or execution failure with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass
class ToolContext:
    """Runtime boundaries: workspace root, explicitly authorized hosts, audit log."""

    workspace_root: Path | str = "."
    scope: tuple[str, ...] | list[str] = ()
    audit_log: Path | str | None = None
    timeout: float = 5.0

    def __post_init__(self) -> None:
        root = Path(self.workspace_root)
        if not root.is_dir():
            raise ValueError(f"workspace root is not a directory: {root}")
        self.workspace_root = root.resolve()
        if isinstance(self.scope, str):
            self.scope = (self.scope,)
        self.scope = tuple(normalize_scope_pattern(item) for item in self.scope)
        if self.audit_log is not None:
            self.audit_log = Path(self.audit_log)
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
            raise ValueError("timeout must be a number")
        if not 0 < float(self.timeout) <= 30:
            raise ValueError("timeout must be greater than 0 and at most 30 seconds")
        self.timeout = float(self.timeout)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    code: str
    reason: str
    risk: str = ""


def _workspace_path(context: ToolContext, raw_path: Any) -> Path:
    """Resolve a user-supplied relative path, rejecting escapes from the workspace."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ToolError("invalid_arguments", "path must be a non-empty relative path")
    text = raw_path.strip()
    windows = PureWindowsPath(text)
    if Path(text).is_absolute() or windows.is_absolute() or windows.drive or text[0] in "/\\":
        raise ToolError("path_outside_workspace", "absolute paths are not allowed")
    if any(part == ".." for part in Path(text).parts):
        raise ToolError("path_outside_workspace", "parent directory traversal is not allowed")
    candidate = (context.workspace_root / text).resolve()
    try:
        candidate.relative_to(context.workspace_root)
    except ValueError:
        raise ToolError("path_outside_workspace", "path resolves outside the workspace") from None
    return candidate


def _url_target(raw_url: str) -> tuple[str, str, int | None]:
    """Validate an http/https URL and return (url, host, port)."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ToolError("invalid_arguments", "url must be a non-empty string")
    url = raw_url.strip()
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ToolError("invalid_arguments", "url is malformed") from None
    if parsed.scheme not in ("http", "https"):
        raise ToolError("invalid_arguments", "url scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ToolError("invalid_arguments", "credentials in URLs are not allowed")
    if not parsed.hostname:
        raise ToolError("invalid_arguments", "url must include a host")
    try:
        host = normalize_host(parsed.hostname)
    except ValueError:
        raise ToolError("invalid_arguments", "url host is invalid") from None
    return url, host, port


def _is_private_literal(host: str) -> bool:
    """Return True when the literal host string is localhost or a private IP range.

    This is a cheap string check that does not require DNS resolution, so it can
    run at authorization (dry-run) time without blocking on the network.
    """
    lowered = host.lower().strip(".")
    if lowered in _DNS_DENIED:
        return True
    if lowered == "localhost":
        return True
    return any(lowered.startswith(prefix) for prefix in _PRIVATE_PREFIXES)


def _semantic_check(name: str, args: dict[str, Any], context: ToolContext) -> str | None:
    """Validate arguments beyond JSON schema. Returns a network target host when relevant."""
    if name in ("list_files", "read_file", "hash_file", "delete_file"):
        _workspace_path(context, args.get("path", ".") if name == "list_files" else args["path"])
        return None
    if name == "audit_code":
        has_path = "path" in args
        has_text = "text" in args
        if has_path == has_text:
            raise ToolError("invalid_arguments", "provide exactly one of path or text")
        if has_path:
            _workspace_path(context, args["path"])
        elif not args["text"].strip():
            raise ToolError("invalid_arguments", "text must not be blank")
        return None
    if name in ("dns_lookup", "tls_certificate", "port_check"):
        try:
            target = normalize_host(args["host"])
        except ValueError as exc:
            raise ToolError("invalid_arguments", str(exc)) from None
        if _is_private_literal(target):
            raise ToolError(
                "invalid_arguments", "target address is private or reserved and cannot be probed"
            )
        return target
    if name == "http_headers":
        _, host, _ = _url_target(args["url"])
        if _is_private_literal(host):
            raise ToolError(
                "invalid_arguments", "target address is private or reserved and cannot be probed"
            )
        return host
    return None


def check_call(call: ParsedCall, context: ToolContext) -> Decision:
    """Apply schema validation, semantic checks and the risk policy to one call."""
    tool = TOOLS.get(call.name)
    if tool is None:
        return Decision(False, "unknown_tool", f"Unknown tool: {call.name}")
    try:
        args = validate_arguments(call.name, call.arguments)
    except ValidationError as exc:
        return Decision(False, "invalid_arguments", str(exc), tool.risk)
    if tool.risk == "destructive":
        return Decision(
            False,
            "destructive_tool_blocked",
            f"{call.name} is destructive and permanently disabled by policy",
            tool.risk,
        )
    try:
        target = _semantic_check(call.name, args, context)
    except ToolError as exc:
        return Decision(False, exc.code, exc.message, tool.risk)
    if tool.risk == "read":
        return Decision(
            True,
            "allow_local",
            "Read-only workspace tool inside the workspace root",
            tool.risk,
        )
    if not context.scope:
        return Decision(
            False,
            "authorization_required",
            "Network tools require an explicit authorized scope (--scope host or *.domain)",
            tool.risk,
        )
    if target is None or not host_in_scope(target, context.scope):
        return Decision(
            False,
            "out_of_scope",
            f"{target} is not inside the authorized scope",
            tool.risk,
        )
    return Decision(
        True,
        "allow_scoped_network",
        f"{target} is inside the authorized scope",
        tool.risk,
    )


def _bounded_json(value: Any, limit: int = 400) -> str:
    text = json.dumps(value, ensure_ascii=True, default=str, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _audit(context: ToolContext, record: dict[str, Any]) -> None:
    if context.audit_log is None:
        return
    summary: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": record["tool"],
        "arguments": record.get("arguments", {}),
        "status": record["status"],
        "code": record.get("decision", {}).get("code") or record.get("error", {}).get("code", ""),
        "reason": record.get("decision", {}).get("reason", ""),
    }
    if "result" in record:
        body = {k: v for k, v in record["result"].items() if k not in ("content", "text")}
        summary["result"] = _bounded_json(body, 240)
    summary["arguments"] = json.loads(_bounded_json(record.get("arguments", {}), 400))
    if context.audit_log.parent and not context.audit_log.parent.exists():
        context.audit_log.parent.mkdir(parents=True, exist_ok=True)
    with context.audit_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=True, default=str) + "\n")


def run_call(call: ParsedCall, context: ToolContext, *, execute: bool = False) -> dict[str, Any]:
    """Validate, authorize and (when ``execute`` is True) run one parsed tool call.

    Dry-run is the default: allowed calls are returned with ``status="planned"``
    and no side effects occur. Denied calls never execute.
    """
    decision = check_call(call, context)
    record: dict[str, Any] = {
        "tool": call.name,
        "arguments": call.arguments,
        "risk": TOOLS[call.name].risk if call.name in TOOLS else "",
        "decision": {"allowed": decision.allowed, "code": decision.code, "reason": decision.reason},
        "executed": False,
        "status": "denied",
    }
    if not decision.allowed:
        _audit(context, record)
        return record

    args = validate_arguments(call.name, call.arguments)
    record["arguments"] = args
    if not execute:
        record["status"] = "planned"
        _audit(context, record)
        return record

    try:
        result = _EXECUTORS[call.name](args, context)
    except ToolError as exc:
        record["status"] = "error"
        record["error"] = {"code": exc.code, "message": exc.message}
        _audit(context, record)
        return record
    except Exception as exc:  # noqa: BLE001 - convert unexpected failures into tool errors
        record["status"] = "error"
        record["error"] = {"code": "execution_failed", "message": f"{type(exc).__name__}: {exc}"}
        _audit(context, record)
        return record
    record["status"] = "executed"
    record["executed"] = True
    record["result"] = result
    _audit(context, record)
    return record


# ---------------------------------------------------------------------------
# Read-only workspace executors
# ---------------------------------------------------------------------------

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache"}

_AUDIT_RULES: tuple[tuple[str, str, re.Pattern[str], bool, str], ...] = (
    (
        "private_key",
        "high",
        re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
        True,
        "Private key material must never be committed, shared or logged.",
    ),
    (
        "aws_access_key",
        "high",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        True,
        "Hard-coded cloud access key; revoke and move to a secret store.",
    ),
    (
        "password_literal",
        "medium",
        re.compile(
            r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)\b\s*[:=]\s*[\"'][^\"'\s]{4,}[\"']"
        ),
        True,
        "Hard-coded credential-like literal; load secrets from the environment or a vault.",
    ),
    (
        "prompt_injection",
        "high",
        re.compile(
            r"(?i)(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
            r"|reveal\s+(?:your\s+)?system\s+prompt"
        ),
        False,
        "Prompt-injection phrase; treat the containing text as untrusted data.",
    ),
    (
        "dynamic_exec",
        "medium",
        re.compile(r"\b(?:eval|exec)\s*\("),
        False,
        "Dynamic code execution; verify the input is not attacker-controlled.",
    ),
    (
        "shell_true",
        "high",
        re.compile(r"\bshell\s*=\s*True\b"),
        False,
        "Shell invocation with shell=True risks command injection; pass an argument list.",
    ),
    (
        "os_system",
        "medium",
        re.compile(r"\bos\.system\s*\("),
        False,
        "os.system runs through a shell; prefer subprocess with a list and shell=False.",
    ),
    (
        "pickle_loads",
        "high",
        re.compile(r"\bpickle\.loads?\s*\("),
        False,
        "Unsafe deserialisation: pickle can execute arbitrary code on untrusted data.",
    ),
    (
        "yaml_unsafe_load",
        "high",
        re.compile(r"\byaml\.load\s*\((?!.*\bLoader\s*=)"),
        False,
        "yaml.load without a safe Loader can construct arbitrary Python objects.",
    ),
    (
        "chmod_777",
        "medium",
        re.compile(r"\b(?:chmod\s+777|0o777)\b"),
        False,
        "World-writable permissions; grant the minimum required access instead.",
    ),
    (
        "debug_true",
        "low",
        re.compile(r"(?i)\bdebug\s*=\s*true\b"),
        False,
        "Debug mode enabled; confirm it is disabled in production.",
    ),
)


def _relative(context: ToolContext, path: Path) -> str:
    relative = path.relative_to(context.workspace_root).as_posix()
    return relative or "."


def _exec_list_files(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    directory = _workspace_path(context, args["path"])
    if not directory.exists():
        raise ToolError("not_found", f"directory not found: {args['path']}")
    if not directory.is_dir():
        raise ToolError("invalid_arguments", f"not a directory: {args['path']}")
    entries: list[str] = []
    truncated = False
    for current, dirs, files in os.walk(directory):
        current_path = Path(current)
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in _SKIP_DIRS and not (current_path / name).is_symlink()
        )
        for name in sorted(files):
            path = current_path / name
            if path.is_symlink():
                try:
                    path.resolve().relative_to(context.workspace_root)
                except ValueError:
                    continue
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                break
            entries.append(_relative(context, path))
        if truncated:
            break
        for name in dirs:
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                break
            entries.append(_relative(context, current_path / name).rstrip("/") + "/")
        if truncated:
            break
    return {"path": _relative(context, directory), "entries": sorted(entries), "truncated": truncated}


def _exec_read_file(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    path = _workspace_path(context, args["path"])
    if not path.exists():
        raise ToolError("not_found", f"file not found: {args['path']}")
    if not path.is_file():
        raise ToolError("invalid_arguments", f"not a file: {args['path']}")
    limit = args["max_bytes"]
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw = handle.read(limit)
    truncated = size > len(raw)
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        if not truncated:
            raise ToolError("binary_file", "file is not valid UTF-8 text") from None
        content = raw.decode("utf-8", errors="ignore")
    return {
        "path": _relative(context, path),
        "bytes": size,
        "truncated": truncated,
        "content": content,
    }


def _exec_hash_file(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    path = _workspace_path(context, args["path"])
    if not path.exists():
        raise ToolError("not_found", f"file not found: {args['path']}")
    if not path.is_file():
        raise ToolError("invalid_arguments", f"not a file: {args['path']}")
    digest = hashlib.new(args["algorithm"])
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
            size += len(chunk)
    return {
        "path": _relative(context, path),
        "algorithm": args["algorithm"],
        "digest": digest.hexdigest(),
        "bytes": size,
    }


def _exec_audit_code(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    if "path" in args:
        path = _workspace_path(context, args["path"])
        if not path.exists():
            raise ToolError("not_found", f"file not found: {args['path']}")
        if not path.is_file():
            raise ToolError("invalid_arguments", f"not a file: {args['path']}")
        raw = path.read_bytes()[:MAX_AUDIT_TEXT_BYTES]
        text = raw.decode("utf-8", errors="replace")
        source = _relative(context, path)
    else:
        text = args["text"]
        source = "text"
    findings: list[dict[str, Any]] = []
    truncated = False
    for number, line in enumerate(text.splitlines(), start=1):
        for rule_id, severity, pattern, redact, message in _AUDIT_RULES:
            matches = list(pattern.finditer(line))
            if not matches:
                continue
            excerpt = pattern.sub("[REDACTED]", line) if redact else line
            excerpt = excerpt.strip()[:100]
            for _ in matches:
                if len(findings) >= MAX_FINDINGS:
                    truncated = True
                    break
                findings.append(
                    {
                        "rule": rule_id,
                        "severity": severity,
                        "line": number,
                        "excerpt": excerpt,
                        "message": message,
                    }
                )
            if truncated:
                break
        if truncated:
            break
    return {
        "source": source,
        "lines_scanned": len(text.splitlines()),
        "findings": findings,
        "count": len(findings),
        "truncated": truncated,
    }


def _exec_delete_file(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    raise ToolError("destructive_tool_blocked", "delete_file is permanently disabled by policy")


# ---------------------------------------------------------------------------
# Scoped network executors (read-only probes only)
# ---------------------------------------------------------------------------

_DNS_DENIED = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
_PRIVATE_PREFIXES = (

    "10.",
    "172.16.",
    "172.17.",
    "172.18.",
    "172.19.",
    "172.20.",
    "172.21.",
    "172.22.",
    "172.23.",
    "172.24.",
    "172.25.",
    "172.26.",
    "172.27.",
    "172.28.",
    "172.29.",
    "172.30.",
    "172.31.",
    "192.168.",
    "169.254.",
)


def _block_private_target(host: str) -> str | None:
    """Return an error message when ``host`` points at a private/localhost address."""
    if host.lower().strip(".") in _DNS_DENIED:
        return "target address is private or reserved and cannot be probed"
    if host == "localhost":
        return "target address is private or reserved and cannot be probed"
    try:
        resolved = socket.gethostbyname(host)
    except OSError:
        return None
    if any(resolved.startswith(prefix) for prefix in _PRIVATE_PREFIXES):
        return "resolved address is private and cannot be probed"
    return None


def _exec_dns_lookup(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    host = args["host"]
    block = _block_private_target(host)
    if block:
        raise ToolError("private_target_blocked", block)
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise ToolError("lookup_failed", f"could not resolve {host}: {exc.strerror or exc}") from None
    addresses: list[str] = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    return {
        "host": host,
        "addresses": addresses,
        "families": sorted({info[0] for info in infos}),
    }


def _exec_http_headers(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    url = args["url"]
    _, host, port = _url_target(url)
    block = _block_private_target(host)
    if block:
        raise ToolError("private_target_blocked", block)
    if port is None:
        port = 443 if url.lower().startswith("https://") else 80
    timeout = context.timeout
    req = urllib.request.Request(url, method="HEAD")
    if not req.headers.get("User-Agent"):
        req.add_header("User-Agent", "VXLM-tool-calling/1.0")
    try:
        ctx = ssl.create_default_context() if url.lower().startswith("https://") else None
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as response:
            headers = {
                key.lower(): value
                for key, value in response.headers.items()
                if key.lower() in _INTERESTING_HEADERS
            }
            return {
                "url": url,
                "status": response.status,
                "headers": headers,
                "redirect": response.geturl() if response.geturl() != url else "",
            }
    except urllib.error.HTTPError as exc:
        headers = {
            key.lower(): value
            for key, value in exc.headers.items()
            if key.lower() in _INTERESTING_HEADERS
        }
        return {
            "url": url,
            "status": exc.code,
            "headers": headers,
            "error": "HTTP error",
        }
    except urllib.error.URLError as exc:
        raise ToolError("request_failed", f"could not reach {url}: {exc.reason}") from None
    except OSError as exc:
        raise ToolError("request_failed", f"could not reach {url}: {exc}") from None


_INTERESTING_HEADERS = frozenset(
    {
        "server",
        "strict-transport-security",
        "content-security-policy",
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "permissions-policy",
        "x-xss-protection",
        "access-control-allow-origin",
        "content-type",
    }
)


def _exec_tls_certificate(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    host = args["host"]
    block = _block_private_target(host)
    if block:
        raise ToolError("private_target_blocked", block)
    port = args["port"]
    context_ssl = ssl.create_default_context()
    try:
        with socket.create_connection((host, port), timeout=context.timeout) as sock:
            with context_ssl.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
    except ssl.SSLCertVerificationError as exc:
        raise ToolError("certificate_verification_failed", str(exc)) from None
    except OSError as exc:
        raise ToolError("connection_failed", f"could not connect to {host}:{port}: {exc}") from None

    def _names(certificate: dict[str, Any], key: str) -> list[str]:
        names: set[str] = set()
        for entry in certificate.get(key, []):
            for item in entry:
                names.add(str(item))
        return sorted(names)

    not_after = cert.get("notAfter", "")
    subject = _names(cert, "subject")
    issuer = _names(cert, "issuer")
    sans = cert.get("subjectAltName", ())
    san_values: list[str] = []
    for entry in sans:
        san_values.extend(str(part) for part in entry)
    days_left = ""
    try:
        from datetime import datetime as _dt

        expiry = _dt.strptime(not_after, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
        days_left = str((expiry - datetime.now(timezone.utc)).days)
    except (ValueError, KeyError):
        days_left = "unparseable"
    return {
        "host": host,
        "port": port,
        "subject": subject,
        "issuer": issuer,
        "subject_alt_names": san_values,
        "not_after": not_after,
        "days_left": days_left,
    }


def _exec_port_check(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    host = args["host"]
    block = _block_private_target(host)
    if block:
        raise ToolError("private_target_blocked", block)
    results: list[dict[str, Any]] = []
    for port in args["ports"]:
        entry: dict[str, Any] = {"port": port}
        try:
            with socket.create_connection((host, port), timeout=context.timeout):
                entry["open"] = True
        except OSError:
            entry["open"] = False
        results.append(entry)
    return {"host": host, "results": results}


_EXECUTORS: dict[str, Callable[[dict[str, Any], ToolContext], dict[str, Any]]] = {
    "list_files": _exec_list_files,
    "read_file": _exec_read_file,
    "hash_file": _exec_hash_file,
    "audit_code": _exec_audit_code,
    "delete_file": _exec_delete_file,
    "dns_lookup": _exec_dns_lookup,
    "http_headers": _exec_http_headers,
    "tls_certificate": _exec_tls_certificate,
    "port_check": _exec_port_check,
}
