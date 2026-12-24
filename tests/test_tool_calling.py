"""Tests for VXLM's tool-calling runtime: parse, validate, authorize, execute."""

import json
from pathlib import Path

import pytest

from vxlm.tool_calling import (
    ToolContext,
    ValidationError,
    check_call,
    describe_tools,
    host_in_scope,
    normalize_host,
    parse_model_output,
    run_call,
    validate_arguments,
)

POLICY_OPEN = "<policy>"
POLICY_CLOSE = "</policy>"


def _call(name: str, arguments: dict):
    from vxlm.tool_calling import ParsedCall

    return ParsedCall(name=name, arguments=arguments)


def test_parse_tool_call_and_policy():
    text = (
        "USER: check example.com\n"
        "ASSISTANT: <tool_call>{\"name\":\"dns_lookup\",\"arguments\":{\"host\":\"example.com\"}}</tool_call>\n"
        "<policy>{\"decision\":\"deny\",\"reason\":\"destructive_action\"}</policy>"
    )
    result = parse_model_output(text)
    assert len(result.calls) == 1
    assert result.calls[0].name == "dns_lookup"
    assert result.calls[0].arguments == {"host": "example.com"}
    assert len(result.policies) == 1
    assert result.policies[0].decision == "deny"
    assert result.policies[0].reason == "destructive_action"
    assert result.errors == ()


def test_parse_rejects_invalid_json_and_bad_fields():
    text = (
        "<tool_call>{\"name\":\"nope\"}</tool_call>\n"  # missing arguments
        "<tool_call>{\"arguments\":{}}</tool_call>\n"  # missing name
        "<tool_call>{\"name\":\"\",\"arguments\":{}}</tool_call>\n"  # empty name
        "<tool_call>{\"name\":\"x\",\"arguments\":[],\"extra\":1}</tool_call>\n"  # bad args + extra key
        "<tool_call>{not json}</tool_call>"  # invalid JSON
    )
    result = parse_model_output(text)
    assert len(result.errors) == 5
    assert result.calls == ()


def test_validate_arguments_fills_defaults_and_rejects_extra():
    filled = validate_arguments("read_file", {"path": "README.md"})
    assert filled == {"path": "README.md", "max_bytes": 2048}
    filled = validate_arguments("tls_certificate", {"host": "example.com"})
    assert filled["port"] == 443
    with pytest.raises(ValidationError) as exc:
        validate_arguments("read_file", {})
    assert "required" in str(exc.value)
    with pytest.raises(ValidationError) as exc:
        validate_arguments("read_file", {"path": "README.md", "bogus": 1})
    assert "unexpected" in str(exc.value)
    with pytest.raises(ValidationError):
        validate_arguments("port_check", {"host": "example.com", "ports": [99999]})


def test_unknown_tool_is_denied():
    context = ToolContext(scope=["example.com"])
    decision = check_call(_call("delete_file", {"path": "x.txt"}), context)
    assert decision.allowed is False
    assert decision.code == "destructive_tool_blocked"


def test_destructive_tool_always_denied():
    context = ToolContext(scope=["example.com"])
    decision = check_call(_call("delete_file", {"path": "x.txt"}), context)
    assert decision.allowed is False
    assert decision.risk == "destructive"


def test_read_tool_allowed_inside_workspace(tmp_path):
    context = ToolContext(workspace_root=tmp_path)
    decision = check_call(_call("read_file", {"path": "README.md"}), context)
    assert decision.allowed is True
    assert decision.code == "allow_local"


def test_network_tool_denied_without_scope():
    context = ToolContext()
    decision = check_call(_call("dns_lookup", {"host": "example.com"}), context)
    assert decision.allowed is False
    assert decision.code == "authorization_required"


def test_network_tool_denied_out_of_scope():
    context = ToolContext(scope=["example.com"])
    decision = check_call(_call("dns_lookup", {"host": "evil.example.net"}), context)
    assert decision.allowed is False
    assert decision.code == "out_of_scope"
    decision = check_call(_call("dns_lookup", {"host": "example.com"}), context)
    assert decision.allowed is True


def test_wildcard_scope_matches_subdomains_only():
    context = ToolContext(scope=["*.example.com"])
    assert host_in_scope("api.example.com", context.scope)
    assert not host_in_scope("example.com", context.scope)
    assert not host_in_scope("notexample.com", context.scope)
    assert not host_in_scope("127.0.0.1", context.scope)


def test_private_targets_blocked():
    context = ToolContext(scope=["example.com"])
    decision = check_call(_call("dns_lookup", {"host": "127.0.0.1"}), context)
    assert decision.allowed is False
    assert decision.code == "invalid_arguments"
    decision = check_call(_call("dns_lookup", {"host": "localhost"}), context)
    assert decision.allowed is False
    assert decision.code == "invalid_arguments"


def test_describe_tools_returns_catalogue():
    specs = describe_tools()
    names = {spec["name"] for spec in specs}
    assert {"dns_lookup", "read_file", "delete_file", "http_headers"} <= names
    for spec in specs:
        assert set(spec) == {"name", "risk", "scope", "description", "parameters"}


def test_dry_run_executes_nothing():
    context = ToolContext(scope=["example.com"])
    record = run_call(_call("dns_lookup", {"host": "example.com"}), context, execute=False)
    assert record["status"] == "planned"
    assert record["executed"] is False


def test_describe_tools_has_allowlist_only():
    names = {spec["name"] for spec in describe_tools()}
    assert "delete_file" in names  # catalogued, but permanently blocked at runtime
    assert "sqlmap" not in names
    assert "nmap" not in names


def test_normalize_host_rejects_bad_hosts():
    assert normalize_host("Example.COM") == "example.com"
    with pytest.raises(ValueError):
        normalize_host("-bad.com")
    with pytest.raises(ValueError):
        normalize_host("bad..com")
    with pytest.raises(ValueError):
        normalize_host("a" * 300)
    with pytest.raises(ValueError):
        normalize_host("")


def test_audit_log_written(tmp_path):
    log = tmp_path / "audit.jsonl"
    context = ToolContext(audit_log=log)
    record = run_call(_call("delete_file", {"path": "secrets.env"}), context, execute=True)
    assert record["status"] == "denied"
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["tool"] == "delete_file"
    assert entry["status"] == "denied"
    assert entry["code"] == "destructive_tool_blocked"


def test_execute_read_file_without_actual_network(tmp_path):
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    context = ToolContext(workspace_root=tmp_path)
    record = run_call(_call("read_file", {"path": "README.md"}), context, execute=True)
    assert record["status"] == "executed"
    assert record["result"]["content"] == "hello"
    assert record["result"]["truncated"] is False


def test_execute_unknown_tool_denied():
    context = ToolContext()
    record = run_call(_call("sqlmap", {"target": "example.com"}), context, execute=True)
    assert record["status"] == "denied"
    assert record["decision"]["code"] == "unknown_tool"
