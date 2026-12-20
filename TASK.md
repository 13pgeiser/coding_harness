# Interrupting the loop to give more context (refine)

It should possible to interrupt (maybe waiting for the end of the
current step to simplify) in order to give more context to the model
(by re-using the the prompt request as-is).

The key combination is open, it could be ESC or re-use of ctrl-c if it's
simpler. We could have a message, next to the spinner, saying that we
will stop after the current step.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md if needed
- commit your changes
