# Robustness

Because LLMs can get stuck repeating the same failing edit or endlessly
re-running a broken test, the harness should act as a referee.

Loop & Repetition Detection

• Identical Action Hashing: Before executing a tool call
  (like edit_file or bash), the harness hashes the tool name and its
  exact arguments. If the model tries to run the exact same command
  or apply the exact same diff twice in a row, the harness blocks it.

• State Oscillation Detection: Advanced harnesses track file hashes
  across turns. If the model alternates between two states
  (e.g., adding an import in Step 3, deleting it in Step 4, and adding
  it back in Step 5), the harness flags a cycle.
• Error Signature Tracking: If the terminal outputs the exact same
  compiler error or stack trace three times consecutively, the harness
  recognizes that the model's current approach is failing.

Automated Interventions & Recovery

When a loop is detected, the harness doesn't crash; it tries to break
the model out of its rut:
• System Prompt Injection: The harness intercepts the loop and injects
  a hidden system message into the conversation history—such as
  "You have already tried this exact edit and it resulted in the same
  error. Stop and try a completely different approach, or ask the
  user for help."
• Context Pruning / Summarization: Loops often happen because the
  context window gets polluted with massive, repetitive error logs.
  The harness may truncate old terminal outputs so the model can focus
  clearly on the original goal.
• Forced Reflection / Planning: Some harnesses temporarily disable
  file-editing tools when a loop is detected, forcing the model to
  output a text-only diagnosis or call a "ask_user" tool before it
  is allowed to touch code again.

Implement a solution.
Make sure to add many tests to check for corner cases.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md if needed
- commit your changes
