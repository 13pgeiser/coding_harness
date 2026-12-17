Implement interactive and non-interactive mode.

If "--exit" is given to the command line, the tool exit when the
model has finished the task. Without the switch, the tool asks the user
for a follow-up prompt. Commands are starting with "/". The first
command is "/exit" to get out of the infinite interactive loop.

Important:

1. if no "--prompt" is given and TASK.md does not exists, the
   tool should directly ask for the prompt. The prompt will be appended
   to the default prompt.

2. The default prompt (main.py:533-539) should be sent first, and only the
   first time: subsequent inputs from the users should continue the
   conversation and thus do not require to send the default prompt again.
   Moreover, the line "Implement TASK.md if it exists.\n"
   can be replaced by "Implement TASK.md\n" and added only if TASK.md
   really exists.

3. When asking the prompt interactively, please support multi-line
   prompt. It's ok to enter an empty line to signify the end of the
   prompt.

At the end, delete TASK.md and run "make check" to verify that all
tests are passing.

Once you're done, update AGENTS.md if needed, and commit your changes.
