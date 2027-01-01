# Build a tool from a wish

Describe a deterministic Python tool in your own words using `agentpilot wish`.
The model can start immediately, ask one question at
a time about missing choices, or explain a limitation. You can delegate a choice.
No plan approval, implementation, adapter, task list or evaluation matrix is required.

The current runner supports a Python 3.12 standard-library `solve(data)` function
with JSON input and output. It works for calculations, text transforms and data
cleanup. It cannot create arbitrary websites, run persistent services, fetch live
data or judge subjective design quality.

## Setup

From the repository root, with Git, Docker and Python 3.11+ available, install the
package into an active virtual environment and cache the sandbox image.

```bash
python -m pip install -e './agentpilot[openai]'
docker pull python:3.12-slim-bookworm
```

For a running loopback model server with structured output support, set its port
and served model name. Set `AGENTPILOT_LOCAL_API_KEY` privately if required.

```bash
export AGENTPILOT_LOCAL_PORT=8000
export MODEL=local:Qwen/Qwen3.5-9B
```

An unprefixed model name selects paid OpenRouter and requires `OPENROUTER_API_KEY`.
The provider receives the wish, code and relevant examples. Creating or changing a
tool can make many requests, including preparation, evaluation research and
confirmation. The batch count limits RSI iterations only. Asking a question also
calls the model. Keep the workspace private. It contains source, prompts, outputs,
provider receipts and private evaluation data. Use a directory you control.

## Run a wish

```bash
agentpilot wish --output runs/wishes/duration --model "$MODEL" --batches 1 \
  --goal 'Convert valid HH:MM:SS text to integer seconds. Hours can exceed 24.'
agentpilot wish --output runs/wishes/duration --status
agentpilot wish --output runs/wishes/duration --ask 'Can it handle 25 hours?'
agentpilot wish --output runs/wishes/duration --change 'Also accept MM:SS.'
```

Use a new directory for each goal. Pass `--program solution.py` or
`--examples examples.json` when creating it to supply a starting implementation
or required JSON pairs such as `[["00:01:00",60],["25:00:00",90000]]`.
When the reported phase is `waiting`, use `--answer 'your decision'` or `--delegate` with the
same output directory. Settings persist across revisions. The CLI runs in the
foreground. `--status` reads the latest state without a model call. Find the
selected artifact under `rNNNNNN/selected.py` when a replacement was confirmed,
or use `rNNNNNN/draft.py` when the initial version was retained.

## What the loop checks

Each revision has its own directory. It reuses the previous program as context
and prepares a fresh evaluation. Use `--ask` for an explanation without changing
the program. Use `--change` for a new revision. A late result cannot overwrite a
newer revision.

The runner checks a draft in a disposable container before preparing the suite.
The evaluator gets your goal, clarifications, changes, examples and choices
you delegated. The preview description and its answer stay out of that goal.
When the calling convention is incomplete, a separate request extracts
missing JSON details from the draft.
User examples constrain the draft, reference and final artifact. The initial
generated suite excludes them from both scored splits. The existing
[project loop](host-coding.md#improving-an-open-ended-evaluation) can improve
tasks, evaluator and program. A replacement must pass confirmation and the user
examples. A failed run can leave an unverified draft. Inspect `--status` before
using the result.
