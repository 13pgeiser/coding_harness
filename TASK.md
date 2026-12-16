Implement the following tools:
- edit_file
- multi_edit
- add range support for read_file.

Focus on robustness! If the operation is not possible, fail with
clear error messages to help the model.

In main(), add, after the current directory, one more line to the
prompt with the list of tools. Something like:

prompt += f"You can use the following tools: {<put the list of tools here>}\n"

Once you're done, update AGENTS.md if needed,
delete TASK.md and commit your changes.
