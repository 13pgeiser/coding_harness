Integrate rich to have a nice terminal UI:

1. Tools execution: boxed (white), stdout in green, stderr in red.

2. Reasoning of the model in an orange / yellow box, the text in orange
   yellow too! Important: reasoning should flow live. The box should
   continue to show the latest reasoning lines, even when the content
   reaches the size of the current terminal window.

3. Step number shoud show the current context usage over the maximum
   context limit (both values should be available from the proxy).

4. Messages from the model should have a vivid violet box around them.

5. A spinner should count the elasped time waiting for the model or
   waiting for the tool execution.

6. All tools should cap the maximum number of lines displayed to
   MAX_TOOL_LINES=50 lines. If the quantity of line is bigger,
   display the number of hidden lines. If MAX_TOOL_LINES is set to 0
   it should display all lines.

7. Show the changes of edit_file and multi_edit as diffs with a red
   background for the lines removed and a green background for the lines
   added.

Once you're done, update AGENTS.md if needed,
delete TASK.md and commit your changes.
