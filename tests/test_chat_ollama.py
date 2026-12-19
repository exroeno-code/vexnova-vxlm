import json
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from scripts.chat_ollama import (
    build_company_user_message,
    build_knowledge_search_request,
    build_messages,
    build_payload,
    format_company_knowledge,
    model_is_available,
    search_company_knowledge,
    validate_intelligence_url,
    validate_local_host,
)


def test_validate_local_host_accepts_default_ollama_address():
    assert validate_local_host("http://127.0.0.1:11434") == "http://127.0.0.1:11434"


@pytest.mark.parametrize(
    "host",
    [
        "https://127.0.0.1:11434",
        "http://example.com:11434",
        "http://127.0.0.1:11434/path",
        "http://user:password@127.0.0.1:11434",
        "http://127.0.0.1:11434/?token=secret",
    ],
)
def test_validate_local_host_rejects_non_loopback_or_ambiguous_urls(host):
    with pytest.raises(ValueError):
        validate_local_host(host)


def test_build_messages_preserves_system_and_bounds_history():
    history = []
    for number in range(10):
        history.extend(
            [
                {"role": "user", "content": f"question {number}"},
                {"role": "assistant", "content": f"answer {number}"},
            ]
        )
    result = build_messages("system rules", history, max_turns=2)
    assert result[0] == {"role": "system", "content": "system rules"}
    assert result[1:] == history[-4:]


def test_build_payload_uses_non_streaming_chat_and_limited_context():
    payload = build_payload(
        "vexnova-assistant",
        [{"role": "user", "content": "Hello"}],
        num_ctx=4096,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    )
    assert payload["model"] == "vexnova-assistant"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 128


def test_model_is_available_handles_default_latest_tag():
    assert model_is_available(
        "vexnova-assistant", {"models": [{"name": "vexnova-assistant:latest"}]}
    )
    assert not model_is_available("qwen3:1.7b", {"models": []})


def test_build_messages_requires_at_least_one_history_turn():
    with pytest.raises(ValueError, match="at least 1"):
        build_messages("system", [], max_turns=0)


def test_model_is_available_rejects_malformed_tags_response():
    assert not model_is_available("vexnova-assistant", {"models": None})


def test_validate_intelligence_url_requires_https_for_remote_hosts():
    assert validate_intelligence_url(
        "https://vexnova-api-production.up.railway.app"
    ) == "https://vexnova-api-production.up.railway.app"
    assert validate_intelligence_url(
        "http://127.0.0.1:8000"
    ) == "http://127.0.0.1:8000"
    for invalid in (
        "http://vexnova.example.com",
        "https://user:secret@example.com",
        "https://example.com/path",
        "https://example.com/?token=secret",
    ):
        with pytest.raises(ValueError):
            validate_intelligence_url(invalid)


def test_build_knowledge_search_request_uses_read_only_bearer_and_post():
    request = build_knowledge_search_request(
        "https://vexnova-api-production.up.railway.app",
        "vxlm-chat.example-secret-token",
        "What is VEXNOVA Intelligence?",
    )
    assert request.method == "POST"
    assert request.full_url.endswith("/knowledge/search")
    assert request.get_header("Authorization") == "Bearer vxlm-chat.example-secret-token"
    assert json.loads(request.data) == {
        "question": "What is VEXNOVA Intelligence?",
        "top_k": 5,
    }


def test_format_company_knowledge_cites_only_public_and_company_passages():
    context = format_company_knowledge(
        [
            {
                "access_scope": "company",
                "source": "exroeno-code/vexnova-ai/README.md",
                "line_start": 10,
                "line_end": 12,
                "revision": "a" * 40,
                "text": "VEXNOVA Intelligence is an early FastAPI RAG backend.",
            },
            {
                "access_scope": "restricted",
                "source": "private/security.md",
                "line_start": 1,
                "line_end": 2,
                "revision": "b" * 40,
                "text": "Restricted content must not be shown.",
            },
        ]
    )
    assert "[S1] exroeno-code/vexnova-ai/README.md:10-12" in context
    assert "VEXNOVA Intelligence is an early FastAPI RAG backend." in context
    assert "Restricted content must not be shown." not in context
    assert "[S2]" not in context


def test_company_user_message_requires_evidence_when_search_is_empty():
    result = build_company_user_message("What services are currently available?", [])
    assert "What services are currently available?" in result
    assert "Do not guess or invent VEXNOVA-specific facts" in result


def test_company_knowledge_format_caps_excerpt_and_context():
    items = [
        {
            "access_scope": "public",
            "source": "exroeno-code/vexnova-vxlm/README.md",
            "line_start": 1,
            "line_end": 100,
            "revision": "c" * 40,
            "text": "X" * 5000,
        }
    ]
    context = format_company_knowledge(items)
    assert len(context) < 1500
    assert "X" * 1200 in context


def test_company_search_rejects_redirect_without_exposing_token():
    token = "vxlm-chat.super-secret-value"
    redirect = HTTPError(
        "https://vexnova-api.example.com/knowledge/search",
        302,
        "Found",
        {},
        None,
    )
    with patch("scripts.chat_ollama.build_opener") as opener_factory:
        opener_factory.return_value.open.side_effect = redirect
        with pytest.raises(RuntimeError, match="redirected") as error:
            search_company_knowledge(
                "https://vexnova-api.example.com",
                token,
                "What is the VEXNOVA project status?",
            )
    assert token not in str(error.value)


def test_company_search_reports_auth_failure_without_leaking_response_body():
    token = "vxlm-chat.super-secret-value"
    denied = HTTPError(
        "https://vexnova-api.example.com/knowledge/search",
        403,
        "Forbidden",
        {},
        None,
    )
    with patch("scripts.chat_ollama.build_opener") as opener_factory:
        opener_factory.return_value.open.side_effect = denied
        with pytest.raises(RuntimeError, match="denied") as error:
            search_company_knowledge(
                "https://vexnova-api.example.com",
                token,
                "What is the VEXNOVA project status?",
            )
    assert token not in str(error.value)
