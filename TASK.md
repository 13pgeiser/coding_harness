# Compaction bug?

It seems compaction is not always triggered when it should.

Full session in failing_coding_harness_session.jsonl

Step 1678 | context 260,132 / 262,144 (99.2%)
Error: model request failed after retries: Error code: 400 - This model's maximum context length is 262144 tokens: the request (264373 tokens) exceeds the available 
context size (262144 tokens) and leaves nothing to generate into; shorten the prompt by at least 2230 tokens
Model request failed; stopping the run.
⠋ Waiting for model (14.1s)phoenix@ai350:~/pgeiser/embedded/tinyusb-ccid$ 
