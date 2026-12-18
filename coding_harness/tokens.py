"""Token counting (tiktoken cl100k_base with a rough offline fallback)."""

from typing import Any

import tiktoken

_encoder: Any = None


def get_encoder() -> Any:
    """The shared cl100k_base encoder, or None when tiktoken is unavailable."""
    global _encoder
    if _encoder is None:
        try:
            _encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001 - offline or unavailable: use heuristic
            return None
    return _encoder


def count_tokens(text: str) -> int:
    """Count tokens with cl100k_base, falling back to a rough heuristic."""
    encoder = get_encoder()
    if encoder is None:
        return max(1, len(text) // 4)
    return len(encoder.encode(text))


def decode_tokens(ids: list) -> str:
    """Decode token ids back to text (empty string without an encoder)."""
    encoder = get_encoder()
    if encoder is None:
        return ""
    return encoder.decode(ids)


def reset_encoder_cache() -> None:
    """Drop the cached encoder (used by tests to simulate failures)."""
    global _encoder
    _encoder = None
