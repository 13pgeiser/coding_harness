# Question tool and /init command.

1. Implement a new tool, allowing to ask for questions if in interactive
   mode only. If the user passed --exit or there is no tty, remove the
   tool from the list being advertised to the model.

2. Add a new command /init which asks the model to update or create
   AGENTS.md. The prompt is available just below, after "---".

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md and or README.ms if needed
- commit your changes

---

**Refresh or create `AGENTS.md`**

 — improve it in place, preserving verified guidance, cutting fluff,
 and reconciling with the current code.

**Investigate:**

- Start with the highest-value sources — README, manifests,
  workspace/lockfiles, build/test/lint/typecheck config, CI and
  pre-commit config, existing instruction files (AGENTS.md,
  CLAUDE.md, cursor/copilot rules), and repo-local OpenCode config.
  Only if still unclear, read a few representative files showing
  how the system is wired. Trust executable config over prose docs.

**Extract:**

- Only facts an agent would otherwise miss — exact and non-obvious
  commands (including single-test/focused verification and required
  ordering), package/monorepo boundaries and real entrypoints,
  toolchain quirks (codegen, migrations, artifacts, env loading),
  test prerequisites and quirks, and constraints worth carrying over
  from existing instruction files.

**Questions:**

- Ask only for things the repo cannot answer (undocumented conventions,
  branch/PR/release expectations, missing prerequisites) — one short
  batch max, via the `question` tool.

**Writing rules:**

- Keep only high-signal, repo-specific content: commands agents would
  guess wrong, non-obvious architecture notes, deviations from
  framework defaults, setup/env gotchas, references to authoritative
  instruction sources. Omit generic advice, tutorials, exhaustive trees,
  obvious conventions, unverifiable claims, and content better placed
  elsewhere. When in doubt, omit.Short sections and bullets; scale
  length to repo complexity.    
