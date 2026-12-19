# VEXNOVA Local Assistant (experimental)

This repository includes a local chat runtime that answers ordinary questions using the upstream Qwen3 1.7B model through Ollama. It is the quickest way to get a useful chat experience while the from-scratch VXLM research model continues to develop.

## Keep the models distinct

- **VXLM Tiny** is VEXNOVA's from-scratch, byte-level research model. Its current 842,496-parameter checkpoint is not a capable chat model.
- **VEXNOVA Local Assistant** is a VEXNOVA-authored prompt and Python client running the upstream Qwen3 1.7B model. The underlying weights were pretrained and post-trained by Qwen; VEXNOVA has not trained those weights.
- The Ollama qwen3:1.7b tag is a Q4_K_M quantized model of about 1.4 GB. Actual RAM use is higher than the model file size. This is a small local model, so it can still make mistakes and is not a substitute for a larger model on demanding tasks.

## Windows quick start

1. Install [Ollama for Windows](https://ollama.com/download) and open it.
2. Open PowerShell in the root of this repository.
3. Download the model:

   \`\`\`powershell
   ollama pull qwen3:1.7b
   \`\`\`

4. Create the VEXNOVA local model alias with the repository's sampling defaults:

   \`\`\`powershell
   ollama create vexnova-assistant -f Modelfile.vexnova
   \`\`\`

5. Install Python 3.10 or newer if it is not already installed, then start the chat:

   \`\`\`powershell
   python -m scripts.chat_ollama
   \`\`\`

The default client talks only to Ollama on http://127.0.0.1:11434; it refuses remote endpoints to avoid accidentally sending private prompts to another machine. If Ollama is not running, open the Ollama app or run ollama serve in another terminal.

## Quick test

You can send one prompt without opening an interactive session:

\`\`\`powershell
python -m scripts.chat_ollama --prompt "Explain what a Python function is with a simple example."
\`\`\`

Useful commands inside the chat: /help, /clear, and /exit.

## Runtime options

\`\`\`powershell
python -m scripts.chat_ollama --model qwen3:1.7b --num-ctx 4096 --max-new-tokens 512
\`\`\`

- --model: Ollama model name. Defaults to the local vexnova-assistant alias.
- --host: local Ollama API address. Only loopback HTTP addresses are allowed by default.
- --num-ctx: context allocated to this local runtime (default 4,096 to limit memory use).
- --max-new-tokens: response limit (default 512).
- --system-prompt: path to the local VEXNOVA assistant rules.

If your laptop runs out of memory or is too slow, close other applications first. The 1.4 GB model download size is not the same as total runtime memory. You can try the smaller qwen3:0.6b tag using ollama pull qwen3:0.6b and --model qwen3:0.6b, but answer quality will be lower.

## Tests

The new client uses only Python's standard library at runtime. Its unit tests require the repository's existing pytest dependency:

\`\`\`powershell
python -m pytest tests/test_chat_ollama.py
python -m pytest
\`\`\`

## Limitations and next steps

- This is a local Ollama chat client, not an inference engine implemented by VXLM.
- No VEXNOVA-specific fine-tuning has been run. The client can be used after the model is downloaded, but it has no private VEXNOVA company knowledge unless supplied in the conversation.
- It does not browse the web, access local files, execute tools, or control the computer.
- The 4,096-token default context is deliberately conservative; do not treat it as the model's maximum context.
- For company-specific answers, build a separate permission-aware retrieval layer that cites approved source documents. Do not fine-tune on confidential data by default.
- A VEXNOVA-trained base model remains a longer-term effort requiring licensed large-scale text data, more compute and held-out evaluation.

The underlying model is published under Apache 2.0. Follow the model, dataset and Ollama distribution terms when adapting or redistributing it.
