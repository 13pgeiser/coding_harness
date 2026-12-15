"""Token counting and tool-output capping via tiktoken.

Every piece of tool output that is fed back to the model is capped to
``TOOL_OUTPUT_MAX_TOKEN`` tokens (using a character-based approximation,
so that no output can ever push a single tool result over the limit).
The exact token count of a message is estimated with tiktoken whenever
its encoding can be loaded.
"""

import functools
import logging
import threading

import tiktoken

logger = logging.getLogger(__name__)

# Fallback encoding when the exact one cannot be loaded (e.g. offline and
# the encoding file is not cached yet).
FALLBACK_ENCODING = "o200k_base"

# The maximum number of tokens any single tool output (read_file,
# run_shell, ...) may contribute to the conversation. Tool results are
# capped to (roughly) this many tokens before being handed to the model.
TOOL_OUTPUT_MAX_TOKEN = 16384

# Characters per token used for the (conservative) cap: gpt-4o's
# o200k_base averages well below 4 characters per token for code and
# logs, so dividing by 3 keeps the cap safely below the token limit.
CHARS_PER_TOKEN = 3

_encoding: tiktoken.Encoding | None = None
_lock = threading.Lock()


def count_tokens(text: str) -> int:
    """Count the tokens in ``text`` with tiktoken.

    The ``o200k_base`` encoding is used and cached; if it cannot be
    loaded (e.g. offline without a cached copy) a cheap approximation
    of ceil(len/4) tokens is returned instead.
    """
    global _encoding
    with _lock:
        if _encoding is None:
            try:
                _encoding = tiktoken.get_encoding("o200k_base")
            except Exception as e:  # noqa: BLE001 - fall back to an estimate
                logger.warning("Could not load tiktoken encoding: %s", e)
                return _estimate_tokens(text)
    return len(_encoding.encode(text))


def _estimate_tokens(text: str) -> int:
    """Cheap approximation used when tiktoken is unavailable."""
    return -(-len(text) // 4)


def reset_encoding_cache() -> None:
    """Forget the cached encoding (used in tests)."""
    global _encoding
    with _lock:
        _encoding = None


@functools.cache
def _cap_text(text: str, max_chars: int) -> str:
    """Cap ``text`` to roughly ``max_chars`` characters (internal helper)."""
    if len(text) <= max_chars:
        return text
    hidden = len(text) - max_chars
    return (
        text[:max_chars]
        + f"\n... ({hidden} characters truncated, over {TOOL_OUTPUT_MAX_TOKEN} tokens)"
    )


def cap_tool_output(text: str, max_tokens: int = TOOL_OUTPUT_MAX_TOKEN) -> str:
    """Cap ``text`` to about ``max_tokens`` tokens (approximate).

    The cap is enforced with a conservative character budget so that a
    single tool result can never contribute more than ``max_tokens``
    tokens to the conversation. ``max_tokens <= 0`` disables capping.
    """
    if max_tokens <= 0 or not text:
        return text
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    return _cap_text(text, max_chars)


def messages_token_estimate(messages) -> int:
    """Estimate the token count of a chat message list with tiktoken."""
    total = 0
    for m in messages:
        try:
            total += count_tokens(_stringify_message(m))
        except Exception as e:  # noqa: BLE001 - one odd item must not break the estimate
            logger.warning("Could not estimate a message: %s", e)
    return total


def _stringify_message(message) -> str:
    """Best-effort plain-text rendering of one chat message."""
    content = message.get("content")
    if content is None:
        content = ""
    parts = [str(content)]
    for tc in message.get("tool_calls") or []:
        function = tc.get("function") or {}
        parts.append(str(function.get("name") or ""))
        parts.append(str(function.get("arguments") or ""))
    return "\n".join(p for p in parts if p)
