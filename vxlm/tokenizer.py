"""A simple, reversible byte tokenizer used for the first experiments.

This is deliberately not a production tokenizer. It avoids an untrained
vocabulary and can encode any valid UTF-8 text without an unknown-token ID.
"""

class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")
