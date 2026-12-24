"""Retry policy shared by every transient LLM request.

Both the agent's streaming completion (:mod:`coding_harness.main`) and the
compaction summarization (:mod:`coding_harness.compaction`) retry a failed
request with the same policy; the constants and the loop live here once, so
a policy change (backoff, jitter, more attempts) is a single edit.

A passed step deadline is NOT a transient failure: the deadline watchdog
(:mod:`coding_harness.deadline`) re-raises immediately instead of sleeping
and retrying a request that is already over the step's time budget.
"""

import time

from coding_harness.deadline import DeadlineExceeded

# Retry settings for transient model request failures.
MAX_RETRY = 2
RETRY_DELAY = 5.0


def retry_request(fn, max_retry: int = MAX_RETRY, delay: float = RETRY_DELAY):
    """Call ``fn()``, retrying transient failures up to ``max_retry`` times.

    ``fn`` is called at most ``max_retry + 1`` times; between the attempts
    the caller sleeps ``delay`` seconds. The failure of the last attempt is
    re-raised to the caller.

    :exc:`~coding_harness.deadline.DeadlineExceeded` is never retried: a
    step that ran past its deadline is cancelled, not retried (the retry
    sleeps would outlive the deadline anyway).
    """
    for attempt in range(max_retry + 1):
        try:
            return fn()
        except DeadlineExceeded:
            raise
        except Exception:
            if attempt >= max_retry:
                raise
            time.sleep(delay)
