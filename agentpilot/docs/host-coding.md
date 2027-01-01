# Use AgentPilot in your coding agent

Use `/agentpilot` (or your host’s spelling below) to prepare and run an RSI experiment. The current agent prepares missing programs, tasks, evaluations and adapters, then starts the existing Arena or core runner when its adapter and evaluation are ready. If a prerequisite is missing, it explains what is needed; it does not replace AgentPilot with its own editing loop.

## Install once

From the repository root:

```bash
python install.py --host codex
```

The installer creates a dedicated runtime in `~/.local/share/agentpilot/host-runtime`, installs the core package, checks it, and adds the `agentpilot` skill. With `uv` installed it selects Python 3.12; otherwise run the installer with Python 3.11+ and working `venv`/pip support. Runtime installation may download Python or build dependencies. It does not change model settings or credentials, install project dependencies, or start a model or benchmark run. Its output gives the exact Python launcher and skill path.

Use `--prefix /path/to/runtime` to choose a different runtime, and `--skill-dir /path/to/skills` to choose a host's skill root. Re-run the same command from an updated checkout to update. An update checks skill-file conflicts before replacing the runtime, preserves unrelated files, and refuses to overwrite a skill changed outside this installer. It never commits or pushes.

If you prefer uv's tool installation:

```bash
uv tool install --python 3.12 ./agentpilot
agentpilot setup --host codex
```

### Supported hosts

Use `python install.py --host NAME`. All hosts use the same skill; the installer selects the host's skill directory and invocation.

| Host | `NAME` | Default skill directory | Invocation |
| --- | --- | --- | --- |
| Codex | `codex` | `~/.agents/skills` | `$agentpilot` or `/skills`; optional desktop plugin below. |
| Claude Code | `claude-code` | `~/.claude/skills` | `/agentpilot` |
| OpenCode | `opencode` | `~/.config/opencode/skills` | CLI: `/agentpilot` (verified with 1.19.5); V2 also supports `@agentpilot`. |
| Cursor | `cursor` | `~/.cursor/skills` | `/agentpilot` |
| GitHub Copilot CLI | `copilot` | `~/.copilot/skills` | `/agentpilot` |
| Meta Muse Code | `muse` | `~/.agents/skills` | `/agentpilot` |
| CodeBuddy Code | `codebuddy` | `~/.codebuddy/skills` | `/agentpilot` |
| Hermes Agent | `hermes` | `~/.hermes/skills` | `/agentpilot` |
| nanobot | `nanobot` | Its configured `workspace/skills` | `$agentpilot` |
| DeepSeek Harness | `dsh` | `~/.agents/skills` | `/agentpilot` with skill support enabled. |
| Grok Build | `grok` | `~/.grok/skills` | `/agentpilot` |
| WorkBuddy | `workbuddy` | ZIP export | Import the emitted ZIP through Skills, then select it. |

OpenCode, Hermes and DSH respect `XDG_CONFIG_HOME`, `HERMES_HOME` and `DSH_AGENTS_HOME`, respectively. nanobot reads its default config, falling back to workspace environment settings; use `--skill-dir` for a separate instance. For another compatible host, use `--host generic --skill-dir /its/documented/skills/path`.

The host needs skill support, local file editing, and command execution. Having a CLI alone does not establish those capabilities. WorkBuddy ZIPs contain an absolute runtime launcher: export on the machine where the skill will run. WorkBuddy and CodeBuddy are distinct products; no WorkBuddy CLI or slash spelling is assumed. Grok Build is the local coding agent, not Grok Bot. Muse here means Meta Muse Code. Restart the host or open a new chat if a new skill is not visible.

The directory integrations follow [AutoSwarm's host setup](https://github.com/HKUDS/AutoSwarm/blob/main/src/autoswarm/setup.py) and the host documentation linked in [the registry](../src/agentpilot/host/hosts.py). Installing a skill lets the host prepare inputs and operate AgentPilot. The formal worker separately needs an adapter for task input, execution options and results; merely having a CLI is insufficient.

<a id="codex-plugin"></a>

### Optional Codex plugin and @ entry

The repository also contains a local Codex plugin. With a Codex CLI that supports plugins, install the runtime, skill and plugin together:

```bash
python install.py --host codex --plugin
```

`--plugin` registers this checkout as a local marketplace and installs its AgentPilot plugin in Codex. The equivalent plugin-only commands are:

```bash
codex plugin marketplace add .
codex plugin add agentpilot@agentpilot-local
```

Alternatively open the repository in Codex and install AgentPilot from the `agentpilot-local` source in Plugins. Start a new chat and select the installed plugin with `@`. Its onboarding skill locates or installs the core runtime and loads the same coding workflow. This is a local plugin with local execution; it has not been published to the public plugin directory. Plugin availability and `@` selection depend on the client; `setup --host codex` alone installs a skill, not a plugin. See the [official plugin guide](https://developers.openai.com/plugins/build/plugins).

### Other components

```bash
python install.py --host claude-code --components agentpilot openspace rsi-arena
```

This adds `/agentpilot`, `/openspace`, and `/rsi-arena` in Claude Code (the names use `$` in Codex CLI). The last two are guided entrypoints to their existing setup flows: OpenSpace still needs its runtime and MCP connection, and Arena still needs the selected benchmark's dependencies, tasks, and model setup. They are installed only when requested and are not included in ordinary coding runs. Colon namespaces belong to a host's plugin system, not these skill names.

## Start in a project

```text
$agentpilot Help me improve this project's performance and make it run faster.
```

A bare invocation also works. The agent reads the project, infers a useful goal where possible and prepares suitable checks. It runs an initial measurement when an evaluator is available. For a performance task, this includes a representative workload and correctness checks. It asks only for essential information it cannot infer. Preparation uses the host's ordinary tools and needs no separate session or JSON plan.

The agent assesses readiness from the actual configuration and evaluation results. With a compatible adapter, working evaluation, model/worker access and budget, it continues into **proposer → worker → eval → policy feedback** through the existing runner. The runner owns candidate changes, run records and recovery. Ordinary project tests still need an environment adapter to enter this loop.

## Datasets and evaluation

**Already configured:** give the agent the runtime configuration or existing run directory. It follows the [Arena integration](../integrations/arena/README.md), [core environment](environment-adapters.md), or [Arena benchmark guide](../../arena/README.md) appropriate to that configuration. The formal UCB/Textual Policy Learning loop and its persisted state remain unchanged.

**Missing task or eval:** the current agent inspects the project, prepares the missing inputs and checks the actual evaluator. For an existing Arena binding it can use the [Arena preparation interfaces](../integrations/arena/docs/preparation.md) without dispatching another worker. When no adapter fits, the host [writes and verifies a task adapter](../src/agentpilot/host/skills/agentpilot/references/adapters.md) before launching the runner. The built-in Arena setup targets Harbor/Terminus 2 on AIME or Terminal-Bench. Other projects can use the Python route below or a [custom core binding](environment-adapters.md).

**Custom eval:** give the command and success criterion, for example: `Use python evaluation/check.py; preserve output quality while reducing runtime.` The agent verifies that it measures the goal and detects relevant failures. Formal runs also require the corresponding task source, worker and environment adapter. A passing test command or static configuration check alone is insufficient.

**Model access:** the Arena research runner can reuse a configured worker CLI's model/login for proposer and Memory policy calls when their API credentials are absent. Use `--proposer-access worker --policy-access worker` to select this explicitly. Task evaluation and UCB embeddings retain their provider requirements; custom core adapters own their own provider assembly. CLI calls retain budget allowances with external billing, so login reuse does not make the entire loop free. See [worker access](../integrations/arena/docs/workers.md#reuse-the-worker-for-proposer-and-policy-calls).

**A/B/C datasets:** use the selected formal environment's protocol. A provides development evidence, B supplies validation feedback, and C is held out until final evaluation. Do not use C to guide subsequent improvement. Discovering project tests does not automatically create these splits.

## Goal-only execution

Use [agentpilot wish](wish.md) to start from a description, resolve missing
requirements and run program and evaluation improvement from the terminal.

For a deterministic Python 3.12 standard-library function with exact JSON output,
the current host can write the [task adapter and starting program](../src/agentpilot/host/skills/agentpilot/references/adapters.md)
directly. This is the default interactive workflow. It works without a model call
during preparation when both files are available.

To test the same path unattended with just a goal, install the core with its
`openai` extra. For paid OpenRouter calls set `OPENROUTER_API_KEY` and `MODEL` to
an authorized key and model supporting structured outputs. For local inference,
use the [loopback configuration](#local-project-inference) below. This example
uses one action. Git and Docker with the specified Python image are required.

```bash
docker pull python:3.12-slim-bookworm
agentpilot project prepare \
  --goal "Extract a Markdown table of contents, skipping fenced code and resolving duplicate anchors." \
  --model "$MODEL" --output runs/markdown --generate-missing --execute --rounds 1
```

* Supply `--program solution.py` or `--adapter adapter.py` to reuse existing inputs.
  The new workspace contains a private Git copy. The files you supply stay unchanged.
* `--generate-missing` authorizes sending the goal and, for a missing adapter, any
  supplied program to the selected model. A separate request extracts any JSON structure
  missing from the goal. The adapter author sees the goal and this optional hint.
  The host withholds the supplied implementation from that author. Inspect
  `evaluation/shape.json` for assumptions that slipped into the hint.
  A missing program is generated from the goal and public contract.
  For generated development inputs, the host keeps the first occurrence
  of each distinct JSON value before pairing. At least two distinct inputs
  must remain. Duplicate inputs in a supplied adapter still fail validation.
  If an unresolved choice changes the answer on a legal input, the
  proposer can ask a precise question in `evaluation/clarification.json`.
  Preparation then stops before scoring. Clarify the goal before retrying.
  Before a generated adapter defines the interface for later
  calls, an independent request uses only the original goal to identify explicit
  top-level JSON types and quotes the relevant passages. If a type lacks a
  verifiable quote, one more call reads the goal alone to resolve it. Unspecified
  types remain open. This call also produces a Python check of input
  preconditions. Missing or malformed code and declared restrictions with
  no way to report them allow one new draft from the original goal alone.
  An unrestricted domain still needs an explicit check returning `None`.
  The host runs the check locally on development and comparison inputs
  and checks the observed input and output types. A violation must cite the
  original goal. Once during public preparation the proposer can challenge
  a rejection by citing the requirement, correcting the predicate and giving
  a nearby illegal input. Both predicates must reject the negative control
  and the replacement must pass the entire public set with the original
  top-level types. If every objection lacks a citation, that same review
  instead derives a fresh predicate from the goal alone. It must clear
  the entire public set. Unresolved conflicts prompt a new draft.
  If a public argument crashes the reference, the host checks the cited
  input type first. A mismatch triggers a fresh draft from the goal and
  the type conflict without passing the malformed implementation.
  If a generated adapter or starter fails during sandbox execution,
  a remaining attempt can start over with a finite traversal derived from
  the request. The host omits the failing source and keeps the original
  limits. An automatically generated starter must also return a JSON value
  for each public development input. Exceptions can trigger a repair within
  the same budget. A wrong answer alone never triggers this retry. A supplied
  starter that returns on some inputs can still enter RSI unchanged.
  If only some inputs in the final generated draft violate cited
  preconditions, the model can write a sandboxed `variant(case)` to
  replace those inputs alone. It receives no labels or implementations.
  The original interface check must accept
  the full revised set, preserving its size, dimensions and all valid inputs.
  A broken predicate or an incompatible top-level type cannot use this path.
  Private examples can never trigger this revision.
  For bad comparison inputs the host requests replacements for just
  those inputs and keeps valid pairs. If direct drafts fail, the proposer
  can write a sandboxed transformation for the remaining public examples.
  Both repairs use the same interface. The host calls `variant(case)`
  with the public `input`, its `dimension` and a `seed` from 0 through 7.
  It pools distinct, legal inputs across preparation attempts and assigns
  one to each missing case. A case with several alternatives can give up
  an input needed by another case. The alternatives add no scored cases.
  Later task revisions can use the same seeds, with no retry based on
  measurements or collisions with protected inputs.
  A separate request solves two short
  development inputs without the reference answers. String outputs stay literal.
  When a negative control duplicates a positive, the host can use the other
  distinct answer to test for a stale result. Both positives must still pass.
  If the controls disagree, a separate implementation computes both before
  proceeding. A potential replacement must also run on the public development
  inputs. An exception gives the author a chance to repair the source within
  the same attempt budget, without receiving any label.
  If the new implementation produces a third answer for a generated control,
  one fresh implementation derived from the goal alone computes every public
  result in reverse input order. It must reproduce one existing implementation
  across all inputs, preserving any agreed control. Either implementation can
  qualify. A separate property must quote the goal, refute every displaced
  control answer in both execution orders and flag no proposed public result.
  Neither call gets the competing answers. After the public review, one
  request compares the two implementations and designs a generator to try
  to separate them. The host draws 64 inputs, removes duplicates and public
  examples and checks the input domain. At least one fresh legal input must
  remain. Both implementations must agree on every retained input. These
  local experiments supply no training examples, scores or policy credit.
  The host then generates private comparisons. Once both halves of the suite
  are frozen, the host replays that same goal-only implementation locally in
  both orders. It must reproduce every final answer, including the private
  comparisons. A mismatch stops preparation before program generation.
  No new draws or model calls can use these results. This recovery path
  never changes a supplied adapter or its controls.
  An independent check compares development results against the goal.
  The response records its calculation separately from any surviving
  objection. A clean review requires an explicit `none` with no objection
  or proposed answer. Only the observed case and its proposed correction
  can enter dispute resolution. The calculation itself supplies no labels.
  A disputed answer requires an independent computation before the
  grader can change. If the objection and both implementations give three
  different answers, the same independent reconstruction, disproof and
  fresh-input challenge used for control conflicts apply here too. The
  reconstruction must still pass the frozen private comparisons.
  Unresolved disagreements stop the handoff. Comparison inputs are then generated
  separately and withheld from the initial program and worker. Check the contract
  and coverage yourself. Different calls to one model can share blind spots.
* Generation from a goal can make up to 38 preparation calls. Each of the two
  three-way conflict checks can use three calls. One call is reserved for
  repairing invalid public examples on the final draft. Adapter, control,
  comparison, fallback transformation, program and up to two independent reference generators each allow
  three attempts. All adapter drafts share the interface review and optional
  type clarification. A completed but unreadable interface review allows one
  new request from the goal alone. Allow one structural repair. If the rebuilt
  input checker has a syntax error, the proposer can correct it once using
  the parser diagnostic and that goal-only draft. If the response was
  unreadable or the checker was blank, the same attempt can produce a
  compact checker from the goal alone. Allow one public challenge
  to the input check and two development
  review calls with one format retry each. Supplied files skip their generation steps. Supplying only
  a program adds one call to extract the interface hint. The runner has its
  own calls and receipts.
* Omit `--execute --rounds 1` to stop at the smoke-tested handoff. When authorized,
  the host can continue directly with `agentpilot run` on the generated
  `runtime.toml`. Execution sends source and development evidence to the selected
  model. The proposer, worker and Memory policy can each make billable calls.
  Rounds count attempted actions, with up to two worker calls per action. They
  impose no dollar ceiling. Use a separate provider limit if required.
* The JSON result includes `feedback` on execution. A valid `adaptive_b` observation
  indicates paired evaluation. A `realization` rejection has no paired measurement.
  Policy updates can occur for either. Check `execution/*/measurements.json` for
  comparison rows and candidate commit IDs. Inspect a candidate with
  `git -C runs/markdown/program show COMMIT:src/solution.py`.
* Keep the output private. It contains the generated evaluation, provider receipts,
  frozen pairs, program and run records. For interrupted execution use
  `agentpilot resume --config runs/markdown/runtime.toml --batch-id batch-1`.
  Preserve unresolved receipts. Use a new workspace if the program or evaluation changes.

A single batch measures deterministic correctness on a fixed set of scenarios.
The host still needs to verify that the measurements capture the goal. Use a
project-specific binding for other objectives such as latency, subjective writing
quality, native builds or tasks requiring external services.

## Improving an open-ended evaluation

Use evaluation research when the host has to discover what to test. A supplied
benchmark such as RSI Arena keeps its own tasks, grading rules and runner. None of
the commands here change Arena. This optional workflow uses the deterministic Python
JSON interface above. It can revise reference answers and add distinct paired cases.
The goal, public interface, existing inputs, controls and exact JSON metric stay fixed.

To prepare from a goal and start both loops in one command, use a **fresh directory**
and an authorized model and budget.

```sh
agentpilot project prepare --goal "$GOAL" --model "$MODEL" --output runs/new-task \
  --generate-missing --execute --rounds 1 --evolve-batches 3
```

For the same starting code and evaluation in two experiments, prepare once without
`--execute`. Run these commands with separate output directories.

```sh
agentpilot project evolve --config runs/new-task/runtime.toml --output runs/fixed \
  --mode fixed --batches 3 --rounds 1
agentpilot project evolve --config runs/new-task/runtime.toml --output runs/research \
  --mode auto --batches 3 --rounds 1 --reviews 2
```

| Mode | What can change in the copy |
| --- | --- |
| `auto` (default) | Both for a generated evaluation. Supplied adapters and snapshots without origin metadata stay fixed. |
| `fixed` | Program only. No evaluation proposer calls. |
| `tasks` | Program and additional paired tasks. Keep the supplied reference. |
| `evaluator` | Program and verified reference corrections. Keep the exact task inputs. |
| `both` | Program, paired extensions and verified corrections. Use for host-authored evaluations when both are open. |

Version copies preserve the original evaluation's provenance. Reusing a version's
config with `auto` follows the same default as the initial snapshot. Pass an
explicit mode again to keep an earlier override.

`--batches` limits how many ordinary Memory batches run. Each plans `--rounds`
actions against one snapshot and updates policy at the batch boundary. Before
each batch the outer proposer may diagnose a coverage gap, request an independent
check of the grader, challenge the suite with a plausible regression, or continue
program research. It can finish early after a batch when both splits pass and
the proposer considers the active scoring targets credible.
`--reviews` (default 2) limits proposals at each boundary, including retries after
rejections. An accepted revision ends that review. If no revision qualifies, the
last verified snapshot remains active. A rejected change can leave a real gap.

The proposer works on the program and, in open modes, on evaluation design.
The worker implements the proposed program edits. In open modes it checks
the proposed diagnosis against the source and the original goal. It can
replace a faulty algorithm when a local change would preserve the defect.
A review, simulation or
independent implementation is a bounded request with its own inputs and
receipt. It has no persistent policy or separate optimization loop. The
evaluation proposer uses English instructions and structured responses. It has
no shell or provider-native tools. The host executes requests at specific points
and validates the results before changing a suite or a program.

| Decision | Structured request | Host responsibility |
| --- | --- | --- |
| Find accidental patterns in generated tasks | Optional `generate(seed)` returning a dimension and an unlabeled input | Run a bounded experiment, exclude protected inputs and check the input domain. |
| Challenge coverage with a weaker solution | Optional `shortcut` implementing `solve(data)` | Check it against public labels and show where it diverges on new trials. |
| Find a counterexample | `trials`, `simulate`, optional `compare` | Resolve the named edit, isolate execution and compare observed outputs. |
| Challenge a shared answer | Optional `invariant` source | Run a separate check on public input and result pairs and return the reported violations. |
| Test a new behavior or plausible shortcut | `add_tasks` with public probes | Verify targets, check which behavior the probes expose and create independent pairs. |
| Investigate a grading defect | `repair_evaluator` with input IDs or corrections | Recompute targets and verify any proposed reference replacement. |
| Assess the current targets | `trust` with optional disputed IDs | Protect the incumbent and check sensitivity to disputed pairs. |
| Continue or stop | `continue_program_rsi` or `finish` | Offer completion after a search batch, respect the budget and verify both splits. |

For a generated evaluation in `both` or `evaluator` mode, the proposer first
sees the goal and unlabeled public inputs alone. It can write a generator
to vary relationships that happen to hold throughout the examples. The host
tries 32 seeds per draft and deduplicates the inputs. A collision with a
private comparison or control ends exploration immediately. Otherwise an
independent check sees the goal and up to four proposed inputs. If every
input fails that check, the generator can be repaired within its existing
attempt budget. The check stays fixed. Accepted examples stay outside new private pairs
and the terminal sample, including when every implementation agrees.
If the checker objects without quoting a real precondition, the host
cannot use that objection to impose a new requirement on the user's
original inputs. Generated evidence still needs a clear result. This applies
to exploration, new task pairs, generated comparison inputs, control
experiments, reference witnesses and terminal samples.
The frozen snapshot can include `unscored_inputs` for the program proposer
and worker. The host selects one short input per dimension within a 4,096
character budget and excludes controls and both scored splits. No dimensions,
predictions or verdicts accompany these inputs. They cannot earn policy credit.

With `continue_program_rsi`, the proposer can name public trials to
investigate in the next batch. The worker already has the development cases.
References to those cases are redundant and add no evidence. Unknown IDs
still invalidate the request. After a verified revision the host can point
to changed development cases. The worker receives a passage from the goal
and public inputs or development IDs in `research_focus`. The host filters
out protected inputs and withholds trial predictions and private comparisons.

In each review a blind simulation can expose disagreements on these inputs
even without hand-written trials. Up to six contrasts appear in
`coverage_trials`, with one compact example per dimension and type of
disagreement. The host alternates between challenged agreements, grader
conflicts and program misses so one kind of evidence cannot fill every slot.
These rows have no predicted label. For any public trial, the host lists
its ID in `observed_differences.shared_answer_conflicts` when the program
and grader return the same answer and the blind simulation returns a
different one. All three must have returned answers. The proposer checks
the disagreement against the goal and can reject the simulation, investigate
the grader or seek more evidence. This summary uses existing results and
requires no extra model call. Only a verified proposal can change the suite.
The model records its calculation in `diagnosis` before choosing
`next_action`. The public decision log retains `reason` and `action`.
The decision receives the trial rows, blind results, checks and prior
dispute status. Earlier hypotheses and explanations remain available to
the investigation stage and in the logs. The host omits them from the
decision request so the model can assess the evidence afresh.

The proposer also designs a small experiment from the goal, incumbent code,
development inputs and public progress. It predicts results before seeing the
answers. For example, two different inputs may have the same required output.
The host runs the program and grader separately and flags disagreements with
predicted equalities. These are hypotheses. A prediction can itself be wrong.

To test whether the current suite would reward a plausible mistake, the
proposer can write a deliberately incomplete `solve(data)`. If it still
passes development, the host shows discrepancies on public trials and
can use it to test proposed additions. Its answers cannot set targets and
the implementation never enters the program archive.

The proposer can also supply a short `violation(pair)` function or leave
`invariant` empty. The function receives one `[input, output]` pair at a time
from development, the initial public trials or the generated coverage inputs.
It can check a necessary
property, such as whether a reported allocation conserves the available total.
Equal pairs share a result. A finding must repeat in reverse input order.
If a check fails on the wider coverage set, ordinary disagreements remain
available. A failure can trigger a blind simulation of the
trials even when the prediction, program and evaluator all agree. The proposer
can also request this independently with `simulate` set to `yes`. The simulation
uses the original goal and unlabeled examples. It also runs against the public
development set. A discrepancy there can trigger investigation even when the
program matches the existing label. Only distinct answers are shown to the
independent diagnosis, without roles or vote counts. A challenged agreement
can appear as a single alternative for independent derivation.
A failed control allows another
draft within the same three attempts without revealing the control.
An invariant supplies evidence only. The proposer may dispute it, and the
host still requires the usual checks for any change to the evaluator.

When the last batch measured alternative programs, the experiment can also
request `compare` with one local candidate name, or return `none`. The host
provides `candidate_changes` with the source diff and IDs of public cases gained
or lost relative to the current program. This includes edits that did not enter
the archive. It withholds private results and admission decisions.
Only a local name can identify a comparison candidate. A valid nomination
survives an empty or malformed trial list. The host withholds an entire trial
set if any input overlaps protected cases. It never identifies a matching row.

Without a nominated candidate, an explicit request for blind simulation
also makes its implementation available for a search against the current program.
The result remains labeled `simulation` and cannot nominate an edit.

For generated evaluations in `both` mode a nominated edit can itself be
challenged against an available blind simulation. A gain over the incumbent
can obscure a second mistake that the candidate shares with the grader.
If no new trial has distinguished the edit from the simulation, the proposer
can decline or design a public search using only those two sources, the
request and public inputs. The host records the actual incumbent, edit,
grader and simulation outputs separately. The result adds no vote, automatic
correction or permission to publish.

If the trials reveal no new difference, the proposer can supply a bounded
Python generator or decline the search. For a candidate comparison the host
calls `generate(covered)` with public development inputs. For a simulation
it calls `generate(seed)` on seeds 0 through 63. Each call produces one
prediction or skips that seed. The proposer can repair a broken simulation
generator up to twice, before any protected-input or outcome checks.
The host runs generators in isolation, accepts at most 64 proposed trials,
runs the actual programs and grader independently, and
returns up to six distinguishing examples, taking one per proposed dimension
first. This limit bounds the review context. A dimension name alone does
not establish semantic diversity. All executed search inputs stay out of
new private pairs. Search results carry no score or admission credit.

When the public evidence conflicts, a separate call receives the original goal
and the distinct answers for each disputed input without their origins. It can
propose smaller follow-up trials to distinguish competing explanations. The
host runs these trials under the same isolation and checks the new observations
against the simulation when available.

The proposer reviews the results, the original goal, the actual development
answers and prior feedback. It receives the public contract when the adapter
was supplied. A generated description can repeat the very mistake under
investigation, so the decision uses the public examples for the interface
instead. The host lists exact differences from the grader
separately for the incumbent, predictions, candidate and simulation.
The proposer decides which results the goal supports and chooses the number
and scope of probes. For `add_tasks`, a trial ID proposes the independently
simulated result when available, otherwise the original prediction. A complete
probe can propose a different answer. Repeated public inputs count once and
conflicting targets for the same input invalidate the draft. For a
repair it can select development and trial IDs to recompute, even if its earlier
prediction was wrong. An empty repair list requests a fresh computation over
the public suite and trials together. A single eligible public ID works
either on its own or in a one-element array. The host checks the same
action permissions in both cases. If an otherwise valid proposal misstates
the probe format or IDs, the host can request a single restatement using
eligible public IDs for the same action. For a malformed, nonempty task
addition with no trial IDs available, the proposer can instead supply one
concrete public example, or decline. The input must be new and undergoes
the full independent checks before it can enter the suite.
The program worker never receives these trial results.
New probes need independent review and an executable reference. A separate request
creates comparison inputs distinct from the public trials and development set.
Before measurement, the author can replace malformed values or duplicates.
If direct generation still fails, the host can run a proposed input transformation
in the sandbox on the remaining unlabeled public examples. If the function
fails to run or simply echoes the public record including its description,
the author can correct its calling convention up to twice. Private measurements
never guide these retries. If a new probe exposes a reference disagreement in
`both` mode it must pass the full correction checks below. In `tasks` mode
the reference stays locked.
A probe can expose a bug in the current program even when it already fails other tasks.
Otherwise a disposable weaker implementation must demonstrate a missed regression
on both splits via [evaluation calibration](environment-adapters.md#calibrating-an-open-ended-evaluation).
Before pairing, the host requests an executable check of the input
preconditions using the original goal and unlabeled public probes. It drops
invalid public drafts and rechecks the coverage inputs against this predicate.
A correction still needs a valid discrepancy. After pairing, the host tests
both halves of every new pair in Docker. An interface conflict, a cited
violation or a failed check rejects the whole extension.
The proposer gets no private input or per-pair verdict. A model can still miss
semantic constraints, especially those that depend on the surrounding context.

Corrections require a demonstrated discrepancy and agreement from two fresh
implementations across the proposed corrections and the surviving coverage
experiment. If they disagree on public examples, one more blind implementation
can adjudicate. It sees the proposed inputs and up to four unlabeled coverage
examples, prioritizing differences even when a proposed answer failed.
Agreement still has to hold across the full experiment.
A failed confirmation can return one small public input and
distinct anonymous answers as `unresolved` for the next experiment. Runtime
errors and vote counts stay out of that evidence. Each implementation sees
the original goal, an optional verbatim clause and
unlabeled public examples. If the proposer paraphrases a clause during a repair,
another call may locate the relevant passage. Only a direct substring of the
original goal can be highlighted. A disagreement on private cases rejects the draft.
For changes to public answers, a fresh request receives only the original
goal and the inputs whose answers would change. This includes incidental
changes to older cases. The proposer can abstain. To compute an answer,
it cites the goal, describes a distinction a shortcut could lose and writes
`derive(data)` to compute a complete answer from scratch. A blind calculation
that defines only the public entry point `solve(data)` also works. The
sandbox chooses the entry point before execution and always uses `derive`
when present, even if it fails. The calculation receives neither implementation
nor any proposed answer. The host checks this calculation
against all revised development answers and frozen positive controls, in
both orders. Abstention, an ungrounded explanation or a mismatch rejects
the revision. The independent executions and private verification remain
mandatory.
Checks run in the same isolated Docker environment. The worker
never receives the grader, control implementations or private comparison rows.
Different model calls can still share a mistake or reject a valid correction.

After a verified correction to a generated evaluator, subsequent open snapshots
carry `repaired_evaluator`. The original description stays in the binding for
audit. The program proposer, worker, later reviews and blind samplers use the
original request and public examples without the superseded description.
Supplied contracts stay in force.

Each accepted change creates a new evaluation version, private Git seed, run and
policy store. The controller remeasures the initial program and admitted candidates
on the new suite before selecting a seed. Within a version the same run continues.
If a program fails to execute while the host remeasures a revision, the
previous suite and archive remain active. During a batch, an execution failure
of the candidate alone is recorded as a rejected attempt with its cost. A
failed parent measurement or persistent Docker launch error still surfaces to
the host. A Docker daemon rejection before the Python entry point starts
can retry once within the original 20-second deadline. The host never retries
an observed program failure or timeout through this path.
Selection ranks by comparison passes, then development passes, retaining the
incumbent on ties. A suite change earns no program improvement credit.

An edit rejected for insufficient evidence can get a fresh paired evaluation
if the proposer compared it and the verified extension kept every old pair and
answer. Only valid, attributable, constraint-passing attempts with a positive
estimate and a negative lower bound qualify. The host freezes a new census
and repeats the ordinary paired estimator and admission rule against the
incumbent on the full new comparison set. Entry to the archive also requires
a net gain on the added private cases. The original rejection and the policy
record remain intact. See `versions[].reassessment` for the originating action,
program digests, plan, evidence, lower bound, fresh gain and decision.

### Exploration, feedback and delivery

**Exploration.** Open modes keep a working candidate in `candidate.py`. A
proposer assesses the credibility of the scored targets. A program that
fails a correct test still has a useful signal for improvement. The proposer
can place a global `hold` on the ranking or name disputed development IDs.
Unknown IDs keep a global hold. With a localized dispute a change must
also lead after removing the complete disputed pairs. This sensitivity check
leaves the actual suite unchanged. Admitted alternatives remain available for
later ranking. A verified repair resolves a localized dispute only where it
changes the public target. A malformed task or repair request with an explicit
`use` leaves the previous ranking decision intact. It cannot clear an earlier
hold. See `preserve_trust` on rejected requests. An invalid trust declaration
still triggers a global hold. The host uses measured differences to select a
working seed without asking a model to vote on the two programs.

For a repair by public ID, the host also includes all development IDs
named in the hold in that same blind audit. Repeated inputs count once.
An explicit global hold or a local hold with every disputed input covered
by the requested public audit allows one reconsideration after independent
execution reproduces every audited answer. The proposer receives its concern,
the original goal and the public inputs. For a global hold it can inspect
the independent implementation and must give each answer. For a local
hold it writes a fresh calculation without seeing either implementation.
This must reproduce every audited answer and frozen positive control in
both orders. Withdrawal requires an explicit `use` decision, a passage
from the goal and an explanation of the error. The host also accepts the
literal word `withdraw` for a verified local retraction.
The rejected correction remains rejected. The host records `prior_trust`
and `withdrawal`. For a local hold it also records `prior_disputed` before
clearing the named objections together. Incomplete execution, an invalid
ID, a partial audit or a protected input prevents withdrawal. Publication
still requires fresh confirmation.

For a generated evaluator, a rejected repair can leave a specific public
counterexample. The proposer must have disputed the development ID. Its
executable check must reject the target while accepting the program answer,
and a blind simulation must reproduce that answer. The host records the
answer digest and tells the proposer which IDs need another audit. A later
`use` can resume exploration. A verified withdrawal or a correction of the
target clears the corresponding objection.

Before confirmation the host replays any remaining counterexamples on the
initial program and the nominee. If the initial program gives the recorded
answer and the nominee switches to the disputed target, the host keeps the
initial program and reports `unresolved_counterexample` with the affected IDs.
These observations cannot increase the score or supply confirmation evidence.

**Learning.** Newly prepared generated evaluations and open-mode versions
record `screen_feedback` in their snapshots. The host reruns each parent and
child comparison in reverse order. A repeat checks stability without adding
evidence. An unstable child fails execution and an unstable parent blocks the
measurement. A valid measurement with passing constraints can still give
a `skip` to the policy. Each declared dimension
contributes one sign of its net change. Matching ignores case and repeated
whitespace. Tied dimensions contribute no sign. The two-sided exact sign
test uses a 0.05 threshold. Positive credit additionally requires a positive
conservative bound. Negative credit requires a negative mean. Constraint
failures keep the usual veto. The archive, measured deltas and feasibility
records remain separate. Inspect `actions[].feedback` for the evidence behind
a skip. Memory can still describe the attempt as unresolved. Reassessment
never assigns retroactive reward. Fixed-mode copies use the original rule.

**Delivery.** A completed open-mode run can compare one challenger
against the starting program. During research and after an interruption,
`best.py` keeps the starting program. An unresolved global hold blocks a
replacement. If the starting program still leads and the final batch has
no priority nomination below, the latest trusted proposer
comparison of an admitted edit tied on both scores can nominate that edit for
the single terminal test. This requires a trusted ranking and leaves batch
selection and policy credit unchanged.

If that leaves no challenger, a proposer comparison can nominate an
inconclusive positive edit for the unused terminal test. The original edit
must qualify for reassessment. A suite change or a dispute clears this
nomination.

A review that verifies a grader correction can make a new nomination with
its own `compare` request. The old score could be negative. The edit must
have a valid, attributable, constraint-passing rejection and must have
failed a public case whose answer the review corrected. The new ranking
must be trusted with no disputes left. The edit must now beat the initial
program on at least one such case and pass the same screening and blind
test below. The report records `proposer_comparison_after_correction`.

The final batch has no subsequent review. A nomination backed by a
verified correction or a public gain retains its place. Otherwise, with
trusted scores, the first final edit in proposal order that passes more
development cases than the initial program takes priority over a tie.
The host commits to that choice using public results alone. Only an
inconclusive positive edit qualifies. If it fails eligibility or screening,
the host stops without testing an earlier tie or another edit.
The report identifies a successful nomination with
`final_batch_inconclusive_gain`.

The host remeasures the edit against the initial program on
both splits. It requires a comparison gain, no lost case and no candidate
error. A failed screen leaves the initial program in place. This path never
changes the archive, batch selection, original rejection or learning credit.
Only the ordinary blind test below can publish the edit. Inspect `nomination`,
`nominated_action`, `candidate.py` and the final `scores`, which include
the challenger even when it never entered the batch archive.
With no challenger there are no terminal calls. A fixed run keeps the
ordinary ranking throughout.

1. Freeze the two program digests, active evaluation, confirmation model,
   random seed, sampling budget and decision rule in `confirmation/plan.json`.
2. Check the input predicate before generating workloads. If the declared
   argument type contradicts every available public probe, ask the proposer
   once to derive the argument and checker from the goal alone. Keep the
   probes local and require a quoted type compatible with them. When the
   checker declares restrictions but has no expression to report a violation,
   ask the proposer to derive it again from the goal alone. An unresolved
   mismatch keeps the original program. This structural check cannot prove
   that the predicate covers all the user's requirements.
3. From the goal and public interface, independently draft one sampler for
   ordinary usage and one for challenging interactions. Neither sees programs,
   scores or private cases. For a generated evaluator, the stress sampler
   request also asks for a short description of a possible failure and
   the input condition that would expose it. This description carries
   no weight in scoring. After a correction the host supplies up to four
   unlabeled development inputs as format hints, excluding protected values.
   Pilot each on 16 seeds. If invalid draws leave
   a single repeated fallback or no valid input, request a repair before
   scoring. The repair can cite the failed input requirement. For a generated
   evaluator, sampler retries use the goal and the same kind of public format
   hints without the generated description. Only a Python syntax error
   returns the sampler's own draft for correction. If the two
   primary samplers produce the same set of valid pilot inputs, even in
   different orders, ask for a different construction within the existing
   draft limit. Persistent duplication blocks confirmation. Different pilot
   sets alone cannot establish semantic diversity. The host counts
   differences between programs on distinct fresh pilots, without looking
   at who wins. See `pilot_differences`. If even unanimous wins on that
   many inputs would fall short of the sign test, the host can request
   a supplemental sampler using only unlabeled public differences. This
   is a sampling decision. Pilots never contribute evidence. If the
   development results tie on every input, the host also checks up to 64
   previously exposed public inputs and can share up to six differences.
   It filters out controls and comparison cases first. This call sees neither
   output and can decline. Keep both original samplers.

   A fresh pilot may expose a result outside the inferred JSON type. Before
   scoring, the proposer can reread the original goal once, without seeing
   the conflicting value, label, input or candidate. To recognize multiple
   return types it must quote a passage for each, including the previously
   inferred type. All other types remain excluded. See `output_type_review`.
   Formal results cannot reopen the interface.

   On the supplemental pilot, check whether the programs behave differently
   on any distinct, previously unseen input. Allow one revision for a
   malformed or truncated response with verified accounting, a failed
   sampler or a tie. Respect an explicit decline. An unresolved dispatch
   stops the run. Ask the proposer to implement
   `vary(data, seed)` using unlabeled public differences. At this point the
   host can include up to six differences from the public experiments even
   if the development inputs already supplied some. It passes a fresh
   copy of one example per seed. It reveals no pilot values,
   outputs, labels or direction of the difference. Use the revision only if
   it reproduces a difference on fresh pilot inputs. Otherwise keep the
   first valid supplement, if any. Exclude pilots from all attempts, including
   discarded drafts. The revision never adds a third sampler to a workload.
   If the last required sampler attempt produces inputs that pass the input
   checker but raise exceptions in the active grader, `pilot_grading_failed`
   reports `pilot_errors` and `pilot_inputs` for that attempt. These counts
   stay local. An incomplete input predicate can also cause such a mismatch.
   Freeze all samplers before drawing 256 private seeds per sampler. Failed
   draws and inputs the checker does not clear consume their budget.
   They supply no evidence and get no replacement draws.
   Exclude repeats from pilots, either split, controls, recorded public
   experiments or another workload. A broken input checker blocks publication.
4. Derive a separate executable reference from the original goal, top-level
   types and unlabeled development inputs. Ask which facts determine the answer
   and which shortcut could discard them. Check controls and verify that the
   reference can run and return the right type on excluded pilots. A repair
   attempt can use the public interface description for formatting. If
   that repair also fails validation, the last attempt for a generated
   evaluator starts over without the description or the failed source.
   It uses the original goal, types and unlabeled inputs.

   Before scoring, check whether this reference and the active grader
   disagree on distinct, previously unseen pilot inputs. On a conflict the
   outer proposer reconstructs a solution from the goal, the top-level types
   and up to eight unlabeled pilot inputs. It receives no source code or
   answers. If a billed response is truncated or malformed, allow one
   compact response using exactly the same input. A failed execution or a
   control disagreement cannot trigger this retry. Check the reconstruction
   on controls and run it on pilots in both orders. A replacement must preserve
   every previously uncontested pilot result.

   If both independent implementations agree on every disputed pilot, ask
   the proposer to challenge their shared assumptions. It sees anonymous
   sources and unlabeled inputs. It can abstain or quote a requirement and
   write an executable check for a necessary property. Run the check across
   the diagnostic pilots in both orders. A reproducible violation confined
   to disputed inputs allows one new derivation from the goal, quoted rule,
   types and unlabeled examples. This derivation sees no code or verdict.
   If it still violates the property on an already challenged input, the
   proposer may try one fresh implementation using the property code as
   an untrusted diagnostic and the remaining unlabeled examples. The host
   withholds prior implementations, actual outputs, grader and identities.
   A new conflict alone cannot prompt a revision. Require
   the final draft to clear the same check, pass controls, preserve all
   uncontested results, run stably and survive the separate distinguishing
   example below. The property alone cannot authorize a switch.

   If the two independent implementations differ only on disputed pilots,
   show the proposer both sources in anonymous order and a small set of
   unlabeled differences. Ask it to identify the faulty assumption, quote
   the requirement and design a tiny distinguishing input. For an ordinary
   disagreement it can instead select a displayed pilot by ID, avoiding
   transcription errors. For a shared error the proposer is asked to
   choose from cases where the property exposed the contradiction. It
   receives neither observed answer. A selected pilot or a suspected shared mistake
   requires a prediction in a separate context containing only the original
   goal and the input. This request asks for a brief `calculation` before the
   complete JSON answer in `verified_output`. A missing calculation leaves
   the dispute unresolved. The text itself earns no credit. For a new example
   in an ordinary disagreement the proposer includes its own prediction.
   The host checks the quote, runs the input checker and tests
   both implementations twice in isolation. A stable, unique match for the
   prediction can justify a switch.

   If the first reconstruction disagreed on disputed inputs and the legal,
   executable example was inconclusive, the proposer can supply one
   independent executable check of a necessary condition. It
   receives no hint about the prediction or results. Run that check on
   anonymous input and output pairs across all diagnostic pilots in both
   orders. For competing feasible results it can instead supply
   `refute(triple)`. Given an input, a claim and an alternative, the function
   must explain why the alternative is legal and strictly better, or return
   `None`. The host exchanges their positions and includes agreements.
   Only a reproducible violation by one implementation, with no
   counterevidence against the other, can distinguish them. An abstention,
   invalid draft or unresolved conflict leaves the original reference in
   place. Exclude the supplied witness from formal scoring even if its
   prediction was rejected.
   Record the decision and frozen source digest in `confirmation/reference.json`.
   The active grader stays fixed. Agreement can still hide a shared mistake.

   Measure both references and programs in forward and reverse order in
   blocks of up to 128 inputs per container. One failed block invalidates
   the comparison. No model sees the terminal examples or the results.
   Each workload must supply a gain that both
   references support. A regression under either reference, a candidate
   exception, an unstable execution or an unusable workload keeps the original.
   A difference between references cannot earn credit.
5. The pooled one-sided exact paired sign test must also meet 0.05.
   `gains` reports raw wins per workload. For the test, all variants
   produced by `vary` from the same public input count as at most one win
   across both workloads. Extra samples conditioned on public contrasts
   without an identifiable parent share one possible win, and receive none
   if a traced variant already earned credit. Their origin is recorded as
   `public_contrasts`. `public_support` reports the combined credit for
   public derivatives. `support` includes independent gains as well. The
   `origins` map in `confirmation/cases.json` links transformed input digests
   to their public source digests. Any regression still blocks publication.
   With no losses this takes at least five supporting wins.
6. Before publication, replay the candidate on the frozen control inputs in
   both orders. An exception or loss of a previously correct control returns
   `control_regression`. A wrong answer already missed by the initial program
   does not by itself block progress. Controls cannot supply wins, change the
   sign test, trigger another nomination or enter feedback. Only `confirmed` replaces
   the original in `best.py`. See `confirmation` in `evolution.json` for the
   verdict. The run closes after this comparison. Keep these results out of
   subsequent proposals, policy feedback and candidate selection.

Both sign tests assume independent symmetric signs under a no-effect hypothesis.
Similar generated cases can be correlated, even with distinct inputs or names.
The tests are safeguards. They give no population accuracy guarantee. Audit the
result against an independent workload before claiming a general improvement.
For stochastic agents or performance metrics, use a binding with repeated paired
measurements and the benchmark's own held-out protocol.

### Local project inference

For `project prepare` and `project evolve`, start an OpenAI-compatible server
on loopback with the chosen model. The server must support strict JSON Schema,
return the served name, a generation ID and token usage, and accept the
`enable_thinking=false` chat template option. For example, with a compatible
vLLM installation and sufficient GPU memory, start the server in one shell.

```bash
vllm serve Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8000 --max-model-len 24576
```

In the runner shell, choose the same port and prefix the served name with
`local:`. On a shared machine protect the server with a key and set
`AGENTPILOT_LOCAL_API_KEY` in the runner environment to match. Keep the key
out of the command line and prepared files.

If your local vLLM server supports `repetition_detection`, you can set
`AGENTPILOT_LOCAL_REPETITION_LIMIT=12` to stop a generation when a pattern
of up to 16 tokens repeats 12 times consecutively. The runner treats a
repetition stop as an incomplete response within the existing retry budget.
Leave this unset for other servers or tasks requiring long literal repetitions.

```bash
export AGENTPILOT_LOCAL_PORT=8000
export MODEL=local:Qwen/Qwen3.5-9B
agentpilot project prepare --model "$MODEL" --output runs/local-demo \
  --goal "Return the distinct integers in a JSON array in order of first appearance." \
  --generate-missing
agentpilot project evolve --config runs/local-demo/runtime.toml \
  --output runs/local-search --batches 2 --rounds 1
```

Local calls go directly to `127.0.0.1` without proxy, redirect or cloud
fallback. The runtime records token counts and a frozen zero API price.
This excludes the cost of hardware and electricity. Leave the model overrides
unset to keep the full project local. An unprefixed override sends that stage's
inputs to OpenRouter and requires its API key. This setting is scoped to the
project adapter. Arena keeps its own configuration and accounting.

**Cost and evidence.** OpenRouter requests incur charges. The optional
`--outer-model` on `project evolve` selects the model for evaluation research only.
By default it also handles the final comparison. Set `--confirmation-model`
before starting a run to use a different model for that comparison,
including the interface check, sampling and independent reference. For example,
pass `--outer-model "$PROPOSER_MODEL" --confirmation-model "$WORKER_MODEL"` to
reuse the program model at confirmation. This keeps one comparison and
the same admission criteria. The selected model's rates apply. Fixed runs
and runs without a challenger make no confirmation calls.
Each review may involve paid calls for experiments, simulation, conflict resolution,
decisions, new code, checks and controls. Allow for one initial coverage
generator with up to two repairs, an input check with optional type clarification
and a blind simulation per review when coverage inputs are available. The
generator and its public inputs are recorded in `coverage/`. Each independent
interface review can redraft an unreadable response once with a shorter
request containing only the goal. A rebuilt input
checker with invalid syntax can receive one parser diagnostic. An empty
or unreadable draft can use that attempt for a compact replacement. A reproduced
correction request can add one reconsideration. Changed public answers require
one blind executable calculation. If the proposer chose to compute a result,
cited the goal and supplied code that Python cannot parse, it can rewrite
the source once before execution. It receives only the same goal and unlabeled
public inputs. An abstention, runtime error or incorrect answer cannot trigger
this rewrite. Allow for an optional candidate
comparison generator and an optional generator with up to two repairs
when searching against a simulation, including a nominated edit challenge,
comparison retries, an input transformation with up to two repairs, a probe restatement when
needed and a separate interface review with optional type clarification on
new public probes. Both this review and the blind coverage experiment can
repair an unusable input check once, before applying it. Terminal confirmation adds an interface
check with optional clarification, one possible argument review for a
conflicting type and one possible input predicate repair,
two sampler drafts and one executable
reference. Each primary draft allows up to three attempts before measurement.
Each workload can add one supplemental sampler request and one revision.
The run can add one goal-only review of conflicting output types.
A pilot conflict can add one blind reconstruction with one optional format
recovery, one executable check, one further derivation for a shared error
with one possible revision, one request for a distinguishing
example and one separate prediction for a shared error or selected pilot.
Agreement between the active grader and the independent reference
on all diagnostic pilots skips this investigation. The costs apply even
when publication is withheld.
Batch limits are not dollar caps. The original prepared
directory stays unchanged.
Keep the output private. Inspect `evolution.json` for decisions, score changes,
admissions and the selected digest, `best.py` for the selected source,
`review-*/` for receipts and `v*/project/` for each version's evaluation and
runtime records. With the combined command these are under `evolution/`.
When present, `review-*/observations.json` records predictions, actual outputs,
suspected contradictions, invariant `violations`, simulations and follow-up
evidence. An unusable optional check leaves an `invariant-error.json` record.
A requested
comparison records `compared` and the alternative's available outputs. The
decision records `compared_program` and the number of search examples passed
to review in `search_differences`. The subset from challenging a nominated edit
is recorded in `candidate_differences`. Inspect `search-trials.json` and
`candidate-search-trials.json` for executed cases, including agreements.
Inspect `trust`, `disputed`
and, when present, `selection` on each version and batch for the ranked program,
outcome and reason. The terminal verification receipts live in `confirmation/`.
An accepted decision's `shared_errors` counts public corrections where the program produced the old grader's wrong answer
under the revised specification. It measures agreement on corrected examples.
Only independent retesting of the selected program establishes whether it improved.
The status `budget_exhausted` means the batch limit was reached.
`planning_exhausted` means the planner exhausted its attempts before
dispatching the next batch. Open-ended runs still apply the single terminal
comparison to an eligible earlier candidate. The status stays unchanged.
In open modes, `summary_exhausted` records a failed batch after the bounded
memory summary attempts are spent. Its measurements remain in the failed
workspace for diagnosis. The host discards its edits, spends that batch
and uses any remaining budget in a fresh workspace seeded from the last
trusted program and frozen evaluation. At the limit only eligible earlier
candidates can enter the single terminal comparison. Interrupted requests
or unresolved accounting still stop execution.
New generated evaluations freeze `summary_guidance` in the project snapshot.
The project provider includes this wording only for memory summaries, to
explain reserved words in the existing lesson format. The core checks and
attempt limits remain unchanged.
Check `confirmation` and `selected` for the delivery decision. Verify actual
paired measurements and skipped actions separately. Each inner batch supports
the normal core resume command using its own config and batch ID. Automatic
restart of the outer controller is not supported.

## Inspect and resume

The installer returns an absolute launcher using its own Python. It accepts core commands such as `validate-config`, `run` and `resume`; use the environment where the selected adapter and provider dependencies are actually installed. Configuration validation alone does not prove that an evaluator runs.

An optional read-only helper suggests existing pytest, unittest, Node, Cargo and Go test commands:

```bash
agentpilot project inspect --cwd /path/to/project
```

It neither executes checks nor creates a session. The agent can also discover and run tests directly with the project's usual tools.

Continue preparation from the conversation and project artifacts. Resume experiments using their original runner and run identity. There is no separate host improvement loop. Re-running installation updates managed skills while protecting local edits.

The [installed skill](../src/agentpilot/host/skills/agentpilot/SKILL.md) contains the routing rules; [formal workflow details](../src/agentpilot/host/skills/agentpilot/references/formal.md) are loaded only when relevant. The agent chooses how to prepare incomplete inputs; the configured runner owns policy learning and evaluation. Commit restrictions still apply: a runner that creates candidate commits cannot be used under a blanket no-commit instruction.
