# Question tool.

There are 2 issues with the question tool.

1. The user does not see what he is currently typing as an answer,
   this is really confusing.

2. The question tool shouldn't be available when "--exit" is provided
   (ie non-interactive).

Below, the latest lines of:

> coding_harness --exit --prompt "Read instructions in MAINTENANCE.md"

The model should not have the opportunity to ask questions with these
flags. It shows a bith the problem number 1. too.

---

Step 15 | context 6,394 / 262,144 (2.4%)
⠸ Waiting for model (4.3s)  (Ctrl-C / ESC: stop after this step to add more context)
question({"question":"The mirror push is blocked: the git credential (netrc-based PAT) lacks the `workflow` scope, and upstream's new 
commits modify `.github/workflows/build.yml`. How would you like to proceed? (a) Update the token scopes and I retry the push, or (b) I 
push a rewritten history that excludes the .github/workflows changes from the mirror, or (c) skip the mirror update for now."})
╭─ question ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ The mirror push is blocked: the git credential (netrc-based PAT) lacks the `workflow` scope, and upstream's new commits modify        │
│ `.github/workflows/build.yml`. How would you like to proceed? (a) Update the token scopes and I retry the push, or (b) I push a       │
│ rewritten history that excludes the .github/workflows changes from the mirror, or (c) skip the mirror update for now.                 │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
question (your answer goes to the model, empty line to finish): 
question (your answer goes to the model, empty line to finish): 
╭─ question: user answer ───────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ c                                                                                                                                     │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
⠇ Waiting for question (31.0s)
╭─ question ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ c                                                                                                                                     │
│ Step duration: 31.1s                                                                                                                  │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Step 16 | context 6,492 / 262,144 (2.5%)
⠴ Waiting for model (4.5s)  (Ctrl-C / ESC: stop after this step to add more context)
╭─ reasoning ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ User selected (c) — skip mirror update for now. Should I clean up? The remote "mirror" has been added to the ioq3 repo. Keep it, or delete it? It │
│ might be useful later. Should I delete it to keep things clean, or leave it? It's a harmless helper remote, but — maybe I should just leave it    │
│ and mention it. Better to summarize.                                                                                                              │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

---
