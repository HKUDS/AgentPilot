# Write a missing task adapter

The current host owns preparation, including the adapter. First look for a compatible
binding, user code, data, tests and evaluator. Preserve supplied files and their semantics.
If only the goal is available, find a suitable starting point or build a useful first
implementation. Do not plant a bug to demonstrate improvement. State any assumptions
about inputs and outputs. Use a separate workspace for new files.

## Deterministic Python tasks

Use this shortcut when the real deliverable can be a single Python 3.12 standard-library
module with a deterministic JSON interface and one correct JSON result per input.
It needs Git, Docker and a local `python:3.12-slim-bookworm` image. It creates a private
Git repository and candidate commits inside the output directory. Respect any restrictions
on commits, containers and model access. OpenRouter runs require the `openai` extra,
`OPENROUTER_API_KEY` and an authorized model supporting structured outputs.

Write the two files yourself using normal editing tools. Reuse matching files unchanged.

* `solution.py` exposes `solve(data)` and returns a JSON value.
* `adapter.py` defines a public `CONTRACT` string explaining the interface, and
  `reference(data)` computes the expected output independently of the program.
* In the adapter, `tasks()` returns a list of triples
  `(dimension, development_input, comparison_input)`. Use at least two pairs.
  Cover each requirement and plausible interactions. Pick the count from the coverage
  needed. Vary concrete inputs within every pair and across the suite.
* `controls()` returns triples `(input, known_correct_output, plausible_wrong_output)`.
  Work these out independently. Include a realistic regression. Use native JSON values
  with string keys, deterministic ordering and finite numbers. Avoid external state.
  The grader compares canonical JSON, including types and array order.

Run the installed launcher with the following arguments. Substitute the actual paths,
goal, and configured model. With both files this preparation makes no provider calls.

```text
project prepare --goal "user goal" --program solution.py --adapter adapter.py --model MODEL --output /fresh/task
```

Inspect `PREPARATION.md` and `evaluation/snapshot.json`. Check the public interface,
reference behavior against known answers, meaningful coverage, repeated development
measurements and a plausible negative control. Diagnose failures and repair the
adapter or setup before handoff. Keep comparison inputs, answers and evaluator source
out of the solver and proposer. Never tune to private results. All-visible passes call
for additional independent challenges when justified by the goal.

Continue with [the core runner](formal.md#custom-core-adapter) using the generated
`runtime.toml`. Verify the worker completed, a candidate commit exists and both versions
were measured on the same cases. Check the observation and policy result. A batch can
update policy after a rejected attempt. Inspect `execution/*/measurements.json` and the
run database before reporting success. Report improvements separately from successful
execution. For interruptions keep the same workspace and use `resume`.

## Other projects

Adapt the project in its own language and runtime. Keep an existing benchmark, grader
or user-specified metric authoritative. When the shortcut would change the objective,
write a project-specific core factory in a separate importable package. Use the
[environment interfaces](https://github.com/HKUDS/AgentPilot/blob/main/agentpilot/docs/environment-adapters.md)
and the installed `agentpilot.project.environment` as a worked example of seeding,
scope-limited worker execution, traces, frozen plans, paired evaluation and feedback.
Replace the task-specific inputs, runtime and measurements. Preserve resource limits
and any existing held-out protocol. Exercise the real grader against the starting
program and a known regression. Use the core handoff after validation.

If a necessary resource, permission or meaningful measurement remains unavailable,
record the failed check and explain the precise remaining dependency. A missing
prebuilt adapter alone is work for the host.
