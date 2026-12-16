# AGENTS.md

Minimal coding harness.

- main.sh creates a venv and launches main.py
- main.py contains the tools: run_shell, read_file, write_file.

Command line parameters (via main.sh / main.py):

- `--base-url`: Base URL of the OpenAI-compatible proxy. Default: `http://localhost:9931/v1`
- `--model`: Model name to use. Default: `None`; if not given, the first model provided by the proxy is used.

Example:

```bash
./main.sh --model my-model
./main.sh --base-url http://localhost:8080/v1
```

When committing, add "Co-authored-by: <your name>"