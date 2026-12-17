Robustness!

1. Add a new parameter --step-timeout with default to 1800s.
   Make sure that any step gets cancelled if it takes more that the step
   timeout to execute it.

2. run_shell should start command in its own process group and on
   timeout SIGKILLs the entire process group so that no dangling
   processes are left. partial output written before the timeout
   is still reported; non-zero exit codes are included in the result.

3. write_file/edit_file/multi_edit should write atomically so an
   interrupted write can never leave a half-written file behind.

4. Invalid tool-call arguments (bad JSON) should be fed back to the model

5. ransient model request failures should be retired (potentially after
   sleeping 5s, default max_retry=2

6. Tool execution (read_file, run_shell, ...) output is limited to
   MAX_TOOL_TOKEN=16384. You can use tiktoken to count.

7. While you're on it. Please make sure that if TASK.md is existing,
   the tool should start right away (ie not interaction), not waiting
   for user input. But it should still enable input prompt at the end
   unless "--exit" as been passed. Please check this. I know it's not
   easy.
   To summarize:
   - "--prompt" given on the command line: this has precedence. Ignore
     TASK.md. Execute the prompt and honor "--exit" at the end. Either
     "--exit" is given -> stop. Not given, ask for more input.
   - Then TASK.md exists (--prompt not given) --> run it! no interaction
     until task done. More input from the user if "--exit" is not given.
     Otherwise stop.
   - Neither "--prompt" not "TASK.md exists" --> ask the user.

8. When at the end of each tool call, it's good to inform the model
   about the step duration.

In the default prompt, inform the model about the run_shell timeout
duration (currently 240s).

Make sure to update the tests.

Once you're done, update AGENTS.md if needed,
delete TASK.md and commit your changes.
