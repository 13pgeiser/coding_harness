"""Pty smoke-test driver: run main() with a mocked, slow-streaming client.

Used by tests/pty_smoke_test.py: the model stream is slow enough to press
ESC mid-stream; the run must survive (queue the interrupt, stop after
the step) instead of dying.
"""

import os
import sys
import tempfile
import time
import types
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, "/home/phoenix/pgeiser/ai/coding_harness")


def make_chunk(content):
    delta = SimpleNamespace(content=content, reasoning=None, tool_calls=None)
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=delta, finish_reason=None)],
    )


class SlowStream:
    def __iter__(self):
        for i in range(6):
            time.sleep(0.5)
            yield make_chunk(f"part {i} ")


class Completions:
    def create(self, *args, **kwargs):
        return SlowStream()


class Client:
    def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=Completions())
        self.models = types.SimpleNamespace(
            list=lambda: types.SimpleNamespace(
                data=[types.SimpleNamespace(id="m", max_model_len=100000)]
            )
        )


def main():
    from coding_harness import main as m

    with mock.patch.object(m, "OpenAI", Client):
        m.main()


if __name__ == "__main__":
    sys.argv = ["coding_harness", "--model", "m", "--prompt", "hello"]
    os.chdir(tempfile.mkdtemp())
    main()
