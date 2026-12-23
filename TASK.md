# Stopping after this step to add more context

1. It would be cleaner to have only:
   "(ESC: stop after this step to add more context)" so that ctrl-c
   "just" stop the tool (as the user would expect it) and ESC stops
   after the step. I guess this could maybe even simplify the
   implementation.

2. This message should not be displayed in non-interactive mode
   (ie --exit passed at the command line)

3. Add a command "/continue" which is just a no-op. It would help
   to continue if ESC has been pressed by mistake. Currently, the user
   must provide a string to continue like in this example (and /continue
   would solve it):
'''
interrupt (add context or /command, empty line to finish):
Stopped after this step; the queued message continues the conversation.
> 
> 
> 
> continue
'''

3. Change the color of "(ESC: stop after this step to add more context)"
   to yellow (currently brown / orange).

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md and or README.md if needed
- commit your changes
