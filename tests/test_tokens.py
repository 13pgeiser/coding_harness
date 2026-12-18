"""Tests for the token counting helpers in coding_harness.tokens."""

from unittest import mock

import coding_harness.tokens as tokens_module
from coding_harness.tokens import (
    count_tokens,
    decode_tokens,
    get_encoder,
    reset_encoder_cache,
)


def test_count_tokens_and_roundtrip():
    text = "hello world, this is a token counting test."
    encoder = get_encoder()
    assert encoder is not None
    assert count_tokens(text) == len(encoder.encode(text))
    assert decode_tokens(encoder.encode(text)) == text


def test_get_encoder_caches():
    assert get_encoder() is get_encoder()


def test_decode_tokens_without_encoder(monkeypatch):
    monkeypatch.setattr(tokens_module, "_encoder", None)
    monkeypatch.setattr(
        tokens_module.tiktoken,
        "get_encoding",
        mock.Mock(side_effect=ValueError("offline")),
    )
    assert get_encoder() is None
    assert decode_tokens([1, 2, 3]) == ""


def test_count_tokens_fallback_heuristic(monkeypatch):
    monkeypatch.setattr(tokens_module, "_encoder", None)
    monkeypatch.setattr(
        tokens_module.tiktoken,
        "get_encoding",
        mock.Mock(side_effect=ValueError("offline")),
    )
    assert count_tokens("abcd") == 1
    assert count_tokens("") == 1  # max(1, 0 // 4)
    assert count_tokens("x" * 40) == 10


def test_reset_encoder_cache(monkeypatch):
    # Keep the test hermetic even without a real tiktoken cache.
    monkeypatch.setattr(tokens_module, "_encoder", "cached")
    reset_encoder_cache()
    assert tokens_module._encoder is None
    # Restore a working encoder for the other tests.
    reset_encoder_cache()
