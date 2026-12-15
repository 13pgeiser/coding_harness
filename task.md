Review the whole application with robustness in mind.
Improve the robustness overall.

For example, if run_shell reaches timeout, make sure the whole process
tree created gets killed correctly to avoid having dangling process still
running in the background.

You may have to update AGENTS.md and README.md
Once you're done, please commit you changes.
