# Core Environment Interface Reference

This reference is for developers implementing AgentPilot's environment bindings. Adding a benchmark through these interfaces requires implementing the task source, action runner, evaluation plan and result integration. The existing runnable workflow and coding-worker setup are documented in the [AIME/Terminal-Bench setup guide](../integrations/arena/README.md).

The [preparation workflow](../integrations/arena/docs/preparation.md) reuses suitable inputs and asks the current host to write and test any missing binding. For deterministic Python transformations the [host adapter guide](../src/agentpilot/host/skills/agentpilot/references/adapters.md) describes the small interface used by `agentpilot project prepare`. See [goal-only execution](host-coding.md#goal-only-execution) for unattended runs. Other projects can implement the interfaces below.

After cloning the repository through [Quick Start](../../README.md#quick-start), install the core from the repository root:

```bash
uv sync --project agentpilot --locked --python 3.12 --extra providers
```

For an offline smoke run, use the synthetic example (requires Git). Its outcomes and costs are simulated:

```bash
mkdir -p agentpilot/runs
uv run --project agentpilot --no-sync agentpilot run --config agentpilot/configs/synthetic.example.toml --run-id example --batch-id example-1 --rounds 2
```

The `native` / `provider` worker options are currently wired into the Arena research workflow. A custom core adapter supplies its own action runner; setting those worker options alone does not create one.

## Adapter Interface

Set `environment.factory` to an importable callable such as `my_adapter:create_dependencies`. AgentPilot calls it with `AppConfig`; it returns `AssemblyDependencies` containing a `ProviderRegistry`, an environment factory, and an optional UCB semantic calibration bundle.

The environment factory receives `BatchAssemblyContext` for each batch and returns `Environment`:

| Required field | Responsibility |
| --- | --- |
| `search_inputs` | A `DurableSearchInputSource` exposing the program and recorded results. Seed the initial program and baseline through `CanonicalSearchReadModelWriter`. |
| `action_runner` | An `ActionRunnerBinding` that runs the worker and evaluation under the active execution lease. |
| `evaluation_plan_freezer` | Freeze the tasks and paired measurements before actions execute. |
| `effectiveness_rule` | Decide whether the measured change is effective. |
| `trace_store` | A run-bound `TraceStore` with persisted Visible-A trace captures and manifests for each selectable program. |
| `definition_reader` | Read definitions from the selected parent's immutable source snapshot. |

UCB also needs compatible embedding providers, calibration, neighborhood predicates, and an applicability builder. The [synthetic adapter](../src/agentpilot/examples/synthetic_adapter.py) shows the complete interface; it uses deterministic stand-ins for external workers and models. The exact types are in [bindings.py](../src/agentpilot/app/bindings.py).

## Run an Implemented Adapter

After implementing the adapter and making its package importable in the AgentPilot environment, copy the [Textual Policy Learning template](../configs/memory.template.toml) to `agentpilot/configs/my-agent.toml`. Replace every `REPLACE_ME` value, set your factory and model profiles, and supply any required credentials in `.env`. The [configuration reference](../configs/README.md) explains the fields.

From the repository root, using the template's default output paths:

```bash
mkdir -p agentpilot/runs
uv run --project agentpilot --no-sync agentpilot run --config agentpilot/configs/my-agent.toml --env-file .env --run-id my-run --batch-id batch-1 --rounds 2
```

Use fresh run and batch IDs for a new run. To continue an interrupted batch, keep its configuration and IDs; see [campaigns and resume](../configs/README.md#campaigns-and-resume).

## Calibrating an open-ended evaluation

When an incumbent passes every check, a weaker version might pass too. An adapter
can use [calibrate_evaluation](../src/agentpilot/evaluation/open_ended.py) between
completed batches to look for these gaps. The function takes an immutable artifact
ID and a goal. On the first call the adapter designs the tasks and dimensions.
Subsequent calls can reuse the same frozen suite.

```python
from agentpilot.evaluation.open_ended import calibrate_evaluation

result = calibrate_evaluation(
    goal,
    incumbent_id,
    adapter,
    suite=previous_suite,  # None on the first call
    positive_controls=equivalent_ids,  # optional, independently prepared alternatives
    max_challenges=2,
    max_revisions=1,
)
```

Implement the four methods of `CalibrationAdapter` in the trusted environment.

1. `design` pairs a development case with a distinct validation case for each
   task. Include the grading rule and all inputs in each specification, or use
   immutable references to them.
2. `evaluate` runs each case against a version. Return one Boolean per task.
   Raise on missing evidence, infrastructure errors or invalid measurements.
3. `challenge` creates a plausible regression using the goal, incumbent and
   development cases. It can abstain. Only a failure on the same task on both
   sides establishes that the current suite already detects the regression.
4. `review` independently checks whether the change hurts the original goal.
   It returns a description of the gap or abstains. A confirmed gap goes back
   to `design` without the counterexample or private validation inputs.

A proposal must preserve all previous verdicts. Each added task must pass on
the incumbent and every equivalent control, and fail on the challenger, on both
sides. Only development feedback can trigger a revision. The first proposal
that passes development gets a single validation attempt. A rejected proposal
leaves the active suite intact.

`result.saturated` reports whether the incumbent passed the active checks.
`result.has_unresolved_gaps` flags confirmed gaps whose proposed checks were
rejected. Inspect `result.attempts` for abstentions and other outcomes. A passing
score or a bounded search cannot establish that a suite is complete.

Keep the suite, controls and attempts private. Give each author, reviewer and
judge an isolated context. The adapter is responsible for hiding version labels
from judges, enforcing split isolation, and persisting observations and provider
receipts for replay. Only expose `result.suite.development` to the solver.
If `suite_id` changes, start a new run with a new evaluation compatibility key
and remeasure candidates on the same suite. Do not modify an in-flight plan,
reuse scores across suites, admit controls to the archive or award solver
Effectiveness for changing an evaluation. Sealed holdouts stay outside this loop.

### Try the text example

The [text adapter](../src/agentpilot/examples/open_ended.py) generates a short
document, designs an initial paired task, and attempts one challenge with up to
one development revision. It uses separate structured completion requests and
caches case verdicts in memory. This standalone example makes paid model calls
and sends the goal and generated text to the configured provider. Use a model
supporting structured Chat Completions with `OPENAI_API_KEY` and `MODEL` set in
the environment. Set `INPUT_USD` and `OUTPUT_USD` to your reference prices per
million tokens. The adapter uses these rates for cost accounting when the
provider returns token counts without a price.

```bash
uv run --project agentpilot --locked --extra openai python -m agentpilot.examples.open_ended \
  --model "$MODEL" --usd-per-million "$INPUT_USD" "$OUTPUT_USD" \
  "Help a first-time attendee prepare for a book club discussion"
```

The example prints the text, public tasks, saturation and calibration outcomes.
It does not start a solver batch or change the default evaluation policy.
