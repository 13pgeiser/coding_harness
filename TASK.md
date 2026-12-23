# Command handling and non-interactive mode

1. Command handling is not working. If the prompt is one line and
   starts with '/' character, it should trigger a command. if the
   command is unknown, print an error message or get back to the prompt
   in interactive mode or simply exit in non-interactive mode (--exit
   command line parameter). Triggering a command should work if passed
   with --prompt "/init" too. Not only when passed from the interactive
   prompt. In short, please unify the processing of commands.

2. "/init" command should feed the request to the model **AND** display
   it to the user to make obvious what's currently happening.

3. In non-interactive mode (--exit command line parameter), the resume
   question ("Resume previous session?") should not be asked and it
   should just be no.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md and or README.md if needed
- commit your changes
