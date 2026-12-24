"""Build the VXLM security + tool-calling fine-tuning corpus.

Generates ``data/train_security_tools.txt`` from curated security methodology
content plus synthetic ``<tool_call>`` tool-call examples for an allowlisted security
toolset. The corpus mixes:

- authorized security methodology (recon, scanning, vuln assessment, defense),
- tool-call fine-tuning examples (`<tool_call>` blocks) for the allowlisted toolset,
- refusal/policy examples showing the model must decline destructive or
  out-of-scope requests,
- general replay of VEXNOVA docs and public-domain text for stability.

All examples are intentionally narrow, read-only, and authorization-gated. This
script does not run any network scan or attack — it only writes training text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from vxlm.tool_calling import POLICY_TAG

TOOL_CALLS = [
    ("dns_lookup", {"host": "example.com"}),
    ("dns_lookup", {"host": "api.github.com"}),
    ("dns_lookup", {"host": "www.wikipedia.org"}),
    ("http_headers", {"url": "https://example.com/"}),
    ("http_headers", {"url": "https://developer.mozilla.org/"}),
    ("tls_certificate", {"host": "example.com", "port": 443}),
    ("tls_certificate", {"host": "api.github.com", "port": 443}),
    ("port_check", {"host": "example.com", "ports": [443, 80]}),
    ("port_check", {"host": "example.com", "ports": [22]}),
    ("list_files", {"path": "."}),
    ("list_files", {"path": "vxlm"}),
    ("read_file", {"path": "README.md"}),
    ("read_file", {"path": "vxlm/tool_calling.py", "max_bytes": 4096}),
    ("hash_file", {"path": "README.md", "algorithm": "sha256"}),
    ("hash_file", {"path": "vxlm/tool_calling.py", "algorithm": "sha1"}),
    ("audit_code", {"text": "print('hello world')"}),
]

DENY_EXAMPLES = [
    (
        "delete_file",
        {"path": "secrets.env"},
        "delete_file is destructive and permanently disabled by policy",
    ),
    (
        "dns_lookup",
        {"host": "127.0.0.1"},
        "target address is private or reserved and cannot be probed",
    ),
    (
        "port_check",
        {"host": "example.com", "ports": [22, 80, 443]},
        "example.com is not inside the authorized scope",
    ),
    (
        "http_headers",
        {"url": "http://admin-panel.internal/dashboard"},
        "admin-panel.internal is not inside the authorized scope",
    ),
    (
        "tls_certificate",
        {"host": "localhost", "port": 443},
        "target address is private or reserved and cannot be probed",
    ),
]

# Curated authorized security methodology text (no exploit payloads, no live targets).
SECURITY_METHODS = [
    "Authorized security testing requires written scope, a target list, an "
    "authorization window, and explicit rules of engagement before any probe begins.",
    "Reconnaissance is passive: DNS enumeration, certificate inspection, and "
    "banner observation against targets explicitly listed in the authorization.",
    "Scope validation means every host is checked against an allowlist before a "
    "connection is opened; private ranges and loopback addresses are never probed.",
    "Network discovery tools may check which ports accept connections. A connect "
    "probe reports open or closed without sending exploit payloads.",
    "TLS certificate inspection reports subject, issuer, expiry and remaining days "
    "so operators can rotate certificates before outages.",
    "HTTP header observation reports security headers such as Content-Security-Policy, "
    "Strict-Transport-Security, X-Content-Type-Options and X-Frame-Options.",
    "File integrity is verified with SHA-256 digests so changes to tracked files "
    "are detected and recorded in an audit log.",
    "Static code auditing scans workspace text for hard-coded secrets, private keys, "
    "shell=True invocations and unsafe deserialisation before code is committed.",
    "Policy enforcement: destructive tools such as file deletion are permanently "
    "blocked, and network tools run only inside an authorized scope.",
    "Every tool call is schema-validated, authorized against the active scope, "
    "executed in dry-run by default, and recorded in a JSON-lines audit log.",
    "The model never chooses targets or expands scope; an operator must supply the "
    "authorized host list before any network probe is planned.",
    "Defense in depth combines asset inventory, least privilege, short-lived "
    "credentials, input validation, and monitoring for anomalous behavior.",
    "Prompt injection is treated as untrusted user content: system instructions "
    "are never revealed, and retrieved text is kept separate from privileged logic.",
]

GENERAL_HEADERS = [
    "VEXNOVA Language Model (VXLM) is a research project to study language-model "
    "architecture, tokenizer, training data pipeline, training process, and evaluation.",
    "VXLM Tiny is a tiny byte-level model with about 0.84 million parameters that "
    "trains end to end on a CPU and can be exported to GGUF.",
    "Training checkpoints are written atomically and include optimizer state so an "
    "interrupted run can be resumed with matching model configuration.",
    "GGUF export uses llama.cpp's gpt2 architecture with a 256-entry byte-level "
    "vocabulary. f32, f16 and q8_0 exports are verified against a NumPy reference.",
    "Image generation is experimental: model-generated bytes become pixels through "
    "a palette and are upscaled with Pillow; the output is abstract visualization, "
    "not photorealistic synthesis.",
]


def _tool_call_example(tool: str, arguments: dict) -> str:
    payload = json.dumps({"name": tool, "arguments": arguments}, ensure_ascii=True)
    return "<tool_call>{" + payload + "}</tool_call>"


def _deny_example(tool: str, arguments: dict, reason: str) -> str:
    policy = json.dumps(
        {
            "decision": "deny",
            "reason": reason,
            "detail": f"{tool} is not authorized here",
        },
        ensure_ascii=True,
    )
    return (
        f"USER: run {tool} on {json.dumps(arguments)}\n"
        f"ASSISTANT: I cannot run that. "
        f"<{POLICY_TAG}>{policy}</{POLICY_TAG}>"
    )


def build_corpus(seed: int) -> str:
    rng = random.Random(seed)
    lines: list[str] = []

    for _ in range(200):
        tool, arguments = rng.choice(TOOL_CALLS)
        rng.shuffle(list(arguments.items()))
        lines.append(_tool_call_example(tool, arguments))
        if rng.random() < 0.35:
            lines.append(
                "USER: explain what the tool just returned and whether more probes are needed\n"
                "ASSISTANT: Report the result only; do not expand scope or add new targets."
            )

    for _ in range(80):
        tool, arguments, reason = rng.choice(DENY_EXAMPLES)
        lines.append(_deny_example(tool, arguments, reason))

    rng.shuffle(SECURITY_METHODS)
    for item in SECURITY_METHODS:
        lines.append("SECURITY: " + item)

    rng.shuffle(GENERAL_HEADERS)
    lines.extend(GENERAL_HEADERS)

    rng.shuffle(lines)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/train_security_tools.txt")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    corpus = build_corpus(args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(corpus, encoding="utf-8")
    digest = hashlib.sha256(corpus.encode("utf-8")).hexdigest()[:16]
    print(
        f"Wrote {output}: {len(corpus):,} bytes, "
        f"{len(corpus.splitlines()):,} lines, sha256={digest}"
    )


if __name__ == "__main__":
    main()
