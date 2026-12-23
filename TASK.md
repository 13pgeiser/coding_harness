# Unified prompt handling

It's time to centralize the handling of the input from the user,
for example in prompt.py. This should include command decoding.
This prompt code should only be used in interactive mode (ie no
--exit given). The spinner should be stop for the duration of the
prompt input but the timeout should still run in background.
