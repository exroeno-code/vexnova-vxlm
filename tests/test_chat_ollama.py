import pytest

from scripts.chat_ollama import build_messages, build_payload, model_is_available, validate_local_host


def test_validate_local_host_accepts_default_ollama_address():
    assert validate_local_host("http://127.0.0.1:11434") == "http://127.0.0.1:11434"


@pytest.mark.parametrize("host", [
    "https://127.0.0.1:11434",
    "http://example.com:11434",
    "http://127.0.0.1:11434/path",
    "http://user:password@127.0.0.1:11434",
    "http://127.0.0.1:11434/?token=secret",
])
def test_validate_local_host_rejects_non_loopback_or_ambiguous_urls(host):
    with pytest.raises(ValueError):
        validate_local_host(host)


def test_build_messages_preserves_system_and_bounds_history():
    history = []
    for number in range(10):
        history.extend([
            {"role": "user", "content": f"question {number}"},
            {"role": "assistant", "content": f"answer {number}"},
        ])
    result = build_messages("system rules", history, max_turns=2)
    assert result[0] == {"role": "system", "content": "system rules"}
    assert result[1:] == history[-4:]


def test_build_payload_uses_non_streaming_chat_and_limited_context():
    payload = build_payload(
        "vexnova-assistant", [{"role": "user", "content": "Hello"}],
        num_ctx=4096, max_new_tokens=128, temperature=0.7, top_p=0.8, top_k=20,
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
