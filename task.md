Integrate rich library to add boxes and colors to the terminal UI.
- Tools execution: boxed, stdout in green, stderr in red, capped to
  max 30 lines (with a message showing how many lines are hidden).
- Reasoning of the model should be displayed live in a blue box and
  thinking should flow continuously.
- Step number (and max step) shoud contain the result of the
  model and it should include the current context usage and
  maximum context limit (found using openai API from the proxy).

Update AGENTS.md, commit your changes when you're done.
