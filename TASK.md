- Move the code in a package (coding_harness).
- Replace main.sh by a Makefile:
  - make run: starts the application, dependency setup.
  - make setup: creates the venv if it does not exists.
  - make mrproper: remove the venv

Once you're done, update AGENTS.md if needed, 
delete TASK.md and commit your changes.
