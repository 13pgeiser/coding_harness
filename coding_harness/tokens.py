"""Token counting (tiktoken cl100k_base with a rough offline fallback)."""

from typing import Any

import tiktoken

# Marker of a head+tail truncation; ``{dropped}`` is the dropped amount and
# ``{unit}`` its unit ("tokens" with an encoder, "characters" without).
TRUNCATE_MARKER = "[... {dropped} {unit} pruned ...]"
# Marker prepended when tool output is capped to its token budget (tail kept).
CAP_MARKER = "[... output truncated to {max_tokens} tokens ...]"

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


def truncate_text(
    text: str,
    max_tokens: int,
    head: int,
    tail: int,
    marker: str = TRUNCATE_MARKER,
) -> str:
    """Keep the head and the tail of ``text``, marking the dropped middle.

    The marker wording is a parameter, so pruned tool outputs (compaction)
    and transcript inputs share this one implementation. Without a tiktoken
    encoder a rough 4-characters-per-token heuristic is used instead.
    """
    if max_tokens <= 0 or count_tokens(text) <= max_tokens:
        return text
    if get_encoder() is None:
        head_chars = head * 4
        tail_chars = tail * 4
        if len(text) <= head_chars + tail_chars:
            return text
        dropped = len(text) - head_chars - tail_chars
        return (
            text[:head_chars]
            + f"\n{marker.format(dropped=dropped, unit='characters')}\n"
            + text[-tail_chars:]
        )
    ids = get_encoder().encode(text)
    if len(ids) <= max_tokens:
        return text
    head_text = decode_tokens(ids[:head])
    tail_text = decode_tokens(ids[len(ids) - tail :])
    dropped = len(ids) - head - tail
    return f"{head_text}\n{marker.format(dropped=dropped, unit='tokens')}\n{tail_text}"


def cap_tokens(text: str, max_tokens: int, marker: str | None = None) -> str:
    """Limit ``text`` to ``max_tokens`` tokens, keeping the most recent tail.

    A ``max_tokens`` of 0 (or less) means "no limit"; content that fits is
    returned unchanged. Without a tiktoken encoder the tail is estimated
    with the rough 4-characters-per-token heuristic.
    """
    if max_tokens <= 0 or count_tokens(text) <= max_tokens:
        return text
    if marker is None:
        marker = CAP_MARKER.format(max_tokens=max_tokens)
    encoder = get_encoder()
    if encoder is None:
        kept_chars = max_tokens * 4
        text = text[-kept_chars:] if kept_chars else ""
    else:
        ids = encoder.encode(text)
        text = decode_tokens(ids[-max_tokens:])
    return f"{marker}\n{text}"


def reset_encoder_cache() -> None:
    """Drop the cached encoder (used by tests to simulate failures)."""
    global _encoder
    _encoder = None
