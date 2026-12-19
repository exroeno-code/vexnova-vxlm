"""Local VEXNOVA chat client for an Ollama-served Qwen3 model.

This client uses the Ollama HTTP API on loopback only. It does not load or
modify VXLM Tiny checkpoints and does not claim the upstream weights as VXLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "vexnova-assistant"
DEFAULT_SYSTEM_PROMPT = Path("prompts/vexnova-assistant.txt")


def validate_local_host(host: str) -> str:
    """Reject remote endpoints so prompts are not silently sent elsewhere."""
    parsed = urlsplit(host)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Ollama host must be a local HTTP address, such as "
            "http://127.0.0.1:11434. Remote endpoints are disabled by default."
        )
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("Ollama host port must be between 1 and 65535")
    return host.rstrip("/")


def build_messages(
    system_prompt: str,
    history: list[dict[str, str]],
    max_turns: int,
) -> list[dict[str, str]]:
    """Keep one system message and a bounded number of recent turns."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    recent = history[-(max_turns * 2):]
    return [{"role": "system", "content": system_prompt}, *recent]


def build_payload(
    model: str,
    messages: list[dict[str, str]],
    *,
    num_ctx: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict:
    return {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": 1.05,
        },
    }


def _request_json(url: str, payload: dict | None = None, timeout: int = 600) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            "Cannot reach local Ollama. Open the Ollama app or run 'ollama serve'."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama did not respond before the request timed out.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Ollama returned an unexpected response format.")
    return result


def model_is_available(model: str, tags_response: dict) -> bool:
    models = tags_response.get("models", [])
    if not isinstance(models, list):
        return False
    wanted = model if ":" in model else f"{model}:latest"
    return any(
        item.get("name") == wanted or item.get("model") == wanted
        for item in models if isinstance(item, dict)
    )


def ask_ollama(host: str, model: str, messages: list[dict[str, str]], *,
               num_ctx: int, max_new_tokens: int, temperature: float,
               top_p: float, top_k: int) -> str:
    payload = build_payload(
        model, messages, num_ctx=num_ctx, max_new_tokens=max_new_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k,
    )
    response = _request_json(f"{host}/api/chat", payload)
    message = response.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Ollama returned no assistant text.")
    return content.strip()


def load_system_prompt(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"System prompt not found: {path}. Run this command from the repository root."
        )
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"System prompt is empty: {path}")
    return prompt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-history-turns", type=int, default=8)
    parser.add_argument("--prompt", help="Send one prompt and exit.")
    args = parser.parse_args()

    try:
        host = validate_local_host(args.host)
        if not args.model.strip():
            raise ValueError("--model cannot be empty")
        if args.num_ctx < 256 or args.max_new_tokens < 1:
            raise ValueError("--num-ctx must be at least 256 and --max-new-tokens must be positive")
        if args.max_history_turns < 1:
            raise ValueError("--max-history-turns must be at least 1")
        if not 0.0 < args.temperature <= 2.0:
            raise ValueError("--temperature must be greater than 0 and no more than 2")
        if not 0.0 < args.top_p <= 1.0 or args.top_k < 1:
            raise ValueError("--top-p must be in (0, 1] and --top-k must be positive")
        system_prompt = load_system_prompt(args.system_prompt)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        tags = _request_json(f"{host}/api/tags", timeout=10)
        if not model_is_available(args.model, tags):
            print(
                f"Model '{args.model}' is not installed. Run 'ollama pull qwen3:1.7b' "
                "and 'ollama create vexnova-assistant -f Modelfile.vexnova'.",
                file=sys.stderr,
            )
            return 2
    except RuntimeError as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 2

    history: list[dict[str, str]] = []
    print(f"VEXNOVA local assistant | model: {args.model} | /help, /clear, /exit")
    if args.prompt is not None:
        prompt = args.prompt.strip()
        if not prompt:
            print("Prompt cannot be empty.", file=sys.stderr)
            return 2
        history.append({"role": "user", "content": prompt})
        try:
            answer = ask_ollama(
                host, args.model, build_messages(system_prompt, history, args.max_history_turns),
                num_ctx=args.num_ctx, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            )
        except RuntimeError as exc:
            print(f"Runtime error: {exc}", file=sys.stderr)
            return 1
        print(answer)
        return 0

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession closed.")
            return 0
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "exit", "quit"}:
            print("Session closed.")
            return 0
        if prompt.lower() == "/clear":
            history.clear()
            print("Conversation history cleared.")
            continue
        if prompt.lower() == "/help":
            print("Commands: /help, /clear, /exit")
            continue

        history.append({"role": "user", "content": prompt})
        try:
            answer = ask_ollama(
                host, args.model, build_messages(system_prompt, history, args.max_history_turns),
                num_ctx=args.num_ctx, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            )
        except RuntimeError as exc:
            history.pop()
            print(f"Error: {exc}", file=sys.stderr)
            continue
        history.append({"role": "assistant", "content": answer})
        print(f"\nVEXNOVA: {answer}")


if __name__ == "__main__":
    raise SystemExit(main())
