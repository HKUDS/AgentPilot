# Build a tool from a wish

Studio is a local, single-user workspace for small deterministic Python tools. Describe
what you want in your own words. The model can start immediately, ask one question at
a time about missing choices, or explain a limitation. You can delegate a choice.
No plan approval, implementation, adapter, task list or evaluation matrix is required.

The current runner supports a Python 3.12 standard-library `solve(data)` function
with JSON input and output. It works for calculations, text transforms and data
cleanup. It cannot create arbitrary websites, run persistent services, fetch live
data or judge subjective design quality.

## Start Studio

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
agentpilot studio --model "$MODEL" --root runs/wishes --port 18771 --batches 1
```

Open the private link printed in the terminal. It grants access to the workspace.
Keep it private. Studio binds to 127.0.0.1. For a remote workstation, forward the
same port over SSH. Each launch issues a new link. Only wishes using the configured
model appear in the sidebar.

An unprefixed model name selects paid OpenRouter and requires `OPENROUTER_API_KEY`.
The provider receives the wish, code and relevant examples. Creating or changing a
tool can make many requests, including preparation, evaluation research and
confirmation. The batch count limits RSI iterations only. Asking a question also
calls the model. Keep the workspace private. It contains source, prompts, outputs,
provider receipts and private evaluation data. Use a directory you control.

## Try and improve

- Start with a concrete goal such as “Convert a duration in HH:MM:SS to seconds.
  Hours may exceed 24. Return an integer.” Include any important constraints.
- A draft becomes available after a sandbox smoke test. Run your own inputs or
  download the version you are viewing. A trial runs locally in a disposable
  container. The model does not receive your trial input automatically.
- Use **问一问** for an explanation of the visible version. Include relevant input
  in your question if needed. Use **改一改** to change the goal. Use **结果有误？**
  to send one input and its expected result as a requirement. A later correction
  for the same input replaces the old expectation.
- You can close the tab and return while the server is running. Keep Studio, the
  model and Docker available. Refreshing the page never starts a new model request.
  After a process interruption, inspect the workspace before requesting a new revision.
  In-flight requests may finish and incur cost after a change.

Each revision has its own directory. It reuses the previous visible artifact as
context and prepares a fresh evaluation for the revised request. A late result
cannot replace a newer revision. User examples constrain the preview, reference
and final artifact. The initial generated suite excludes them from both scored
splits. The existing [project loop](host-coding.md#improving-an-open-ended-evaluation)
can improve tasks, evaluator and program. A replacement must pass confirmation
and the user examples. Otherwise the draft remains available. Internal checks are
evidence about the generated cases only. A program and its evaluator can still
share a mistake.

## Use the same workflow from a terminal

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
