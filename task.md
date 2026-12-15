Remove the max_step limit and replace it by:
- Configurable step timeout (ie cmd line parameter), default 1800s,
  valid for all steps.
- A verification that the the model request is not identical to the last
  five requests. In this case, refuse the operation and write a clear
  message. Goal is to avoid endless loops.

Feel free to improve robustness even further.

Update AGENTS.md and README.md if needed.
Commit your changes when you're done.
