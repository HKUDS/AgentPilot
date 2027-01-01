"""Prepare the standard core handoff for a host-authored task."""

from __future__ import annotations

import hashlib
import json

from agentpilot.app.runtime_config import load_app_config
from agentpilot.domain.common import canonical_json, require_text, utc_now

from .author import prepare_inputs
from .coverage import unscored_inputs
from .models import SUMMARY_GUIDANCE, is_local, provider, save
from .repository import ENTRY, Repository
from .sandbox import resolve_image


def digest(value: str):
    return hashlib.sha256(value.encode()).hexdigest()


def runtime(model, identity):
    local = is_local(model)
    profile = f"""provider = "{'local' if local else 'openrouter'}"
model = {json.dumps(model, ensure_ascii=False)}
max_output_tokens = 8192
temperature = 0.2
disable_reasoning = true"""
    return f"""[policy]
method = "memory"
direction_slate_size = 1
max_planning_attempts = 2

[policy.proposer]
{profile}
max_proposer_turns = 6
max_trace_reads = 3
max_repository_reads = 3
max_read_bytes = 24576
max_scope_refs = 4
max_new_paths = 1

[policy.memory]
max_chars = 8192

[policy.memory.ranker]
{profile}

[policy.memory.summarizer]
{profile}

[runtime]
database_path = "results.sqlite3"
runs_root = "execution"
worker_slots = 1
sqlite_timeout_seconds = 10.0
lease_ttl_seconds = 120.0
lease_renew_interval_seconds = 15.0
require_provider_reported_cost = {'false' if local else 'true'}

[environment]
factory = "agentpilot.project.environment:create_dependencies"
identity = "python-json-v1-{identity}"

[environment.settings]
model = {json.dumps(model, ensure_ascii=False)}
snapshot = "{identity}"
"""


def prepare(
    *, goal, program, adapter, output, model, generate_missing=False, examples=(), _parent_snapshot=None,
    _screen_feedback=None, _coverage=(), _repaired=False,
):
    goal = require_text(goal, "goal")
    model = require_text(model, "model")
    missing = program is None or adapter is None
    if missing and not generate_missing:
        raise ValueError("Supply host-written --program and --adapter or opt into --generate-missing")
    initial = program.read_bytes().decode() if program else None
    grader = adapter.read_bytes().decode() if adapter else None
    image = resolve_image()
    client = provider(model) if missing else None
    root = output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    evaluation = root / "evaluation"
    evaluation.mkdir()
    source, binding, contract, suite, controls, baseline = prepare_inputs(
        image,
        goal,
        initial,
        grader,
        evaluation,
        model,
        client,
        examples=examples,
    )
    revision = Repository(root / "program").seed(source)
    (evaluation / "adapter.py").write_bytes(binding.encode())
    # Internal version copies always pass a file. Preserve the original source
    # of authority so that reusing their config does not silently change auto mode.
    generated = adapter is None or (
        _parent_snapshot is not None and _parent_snapshot.get("evaluation_origin") == "generated"
    )
    snapshot = {
        "image": image,
        "screen_feedback": generated if _screen_feedback is None else _screen_feedback,
        "evaluation_origin": "generated" if generated else "supplied",
        "revision": revision,
        "adapter_sha256": digest(binding),
        "contract": contract,
        "suite": suite,
        "controls": controls,
        "baseline": baseline,
        "measured_at": utc_now(),
    }
    if generated and snapshot["screen_feedback"]:
        snapshot["summary_guidance"] = SUMMARY_GUIDANCE
        if _repaired or (_parent_snapshot or {}).get("repaired_evaluator"):
            # Keep the frozen binding intact. Its original prose may still
            # describe the bug that independent execution just corrected.
            snapshot["repaired_evaluator"] = True
        if _coverage:
            examples = unscored_inputs(_coverage, suite, controls)
            if examples:
                snapshot["unscored_inputs"] = examples
    identity = digest(canonical_json(snapshot))
    save(evaluation / "snapshot.json", snapshot)
    (root / "execution").mkdir()
    config = root / "runtime.toml"
    config.write_text(runtime(model, identity), encoding="utf-8")
    load_app_config(config)
    passed = sum(row["passed"] for row in baseline.values())
    access = (
        "AGENTPILOT_LOCAL_PORT and optionally AGENTPILOT_LOCAL_API_KEY"
        if is_local(model) else "OPENROUTER_API_KEY"
    )
    instructions = f"""# Python task

{goal}

{contract}

The entrypoint is `program/{ENTRY}:solve` at {revision}. Only this file is editable.
The host adapter is `evaluation/adapter.py`. The frozen pairs, control examples,
image ID and repeated development smoke results are in `evaluation/snapshot.json`.
The starting program passed {passed}/{len(baseline)} development cases. Each comparison
pair has equal weight. The grader compares exact JSON results. No sealed test is implied.

Use Git, Docker with the recorded image, AgentPilot with its openai extra, and
{access} for {model}. Review the contract, controls and coverage before
running. From this directory use the authorized IDs and number of rounds.

```sh
agentpilot validate-config --config runtime.toml
agentpilot run --config runtime.toml --run-id RUN --batch-id BATCH --rounds N
agentpilot resume --config runtime.toml --batch-id BATCH
```

Keep this directory private. See results.sqlite3 and execution/ for actual run evidence.
"""
    (root / "PREPARATION.md").write_text(instructions, encoding="utf-8")
    save(
        root / "prepared.json",
        {
            "schema": "agentpilot-preparation/v1",
            "program": {"path": "program", "revision": revision, "entrypoint": ENTRY + ":solve"},
            "evaluation": {"kind": "core_config", "adapter": "evaluation", "config": "runtime.toml"},
            "sources": [
                {
                    "path": "program",
                    "url": str(program.resolve() if program else root / "program"),
                    "revision": revision,
                },
                {
                    "path": "evaluation/adapter.py",
                    "url": str(adapter.resolve() if adapter else evaluation / "adapter.py"),
                    "revision": digest(binding),
                },
                {
                    "path": "evaluation/snapshot.json",
                    "url": str(evaluation / "snapshot.json"),
                    "revision": identity,
                },
            ],
        },
    )
    return {
        "status": "prepared",
        "run_id": "project-" + identity[:12],
        "config": str(config),
        "manifest": str(root / "prepared.json"),
        "contract": contract,
        "pairs": len(baseline),
        "development_passed": passed,
        "controls": len(controls),
    }
