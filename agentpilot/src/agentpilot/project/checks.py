"""Freeze the host's paired tasks and reference answers outside the editable program."""

from __future__ import annotations

import json

from agentpilot.domain.common import canonical_json, require_text
from agentpilot.evaluation.open_ended import Suite, Task

from .sandbox import invoke


class ControlMismatch(ValueError):
    """A known positive or negative control gave the wrong verdict."""


def _triples(rows, label):
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, list) or len(row) != 3 for row in rows)
    ):
        raise ValueError(f"{label} must return a nonempty list of triples")
    return rows


def answers(image, source, mode, inputs):
    results = invoke(image, source, mode, inputs)
    if (
        not isinstance(results, list)
        or len(results) != len(inputs)
        or any(not isinstance(row, dict) or set(row) not in ({"answer"}, {"error"}) for row in results)
    ):
        raise ValueError(f"invalid {mode} output")
    return results


def matches(result, expected):
    return "answer" in result and canonical_json(result["answer"]) == canonical_json(expected)


def check_inputs(rows):
    if len(rows) < 2:
        raise ValueError("need at least two independent tasks for paired admission")
    seen = {}
    for label, value in rows:
        key = canonical_json(value)
        if key in seen:
            raise ValueError(f"duplicate inputs in {seen[key]} and {label}. Use a distinct scenario")
        seen[key] = label


def check_controls(image, source, controls):
    _triples(controls, "controls()")
    results = answers(image, source, "reference", [c[0] for c in controls])
    for i, (_, expected, wrong) in enumerate(controls):
        if matches({"answer": wrong}, expected):
            raise ControlMismatch(f"control {i} has identical positive and negative outputs")
        if not matches(results[i], expected):
            raise ControlMismatch(
                f"control {i} disagrees with the reference. Known output: {expected!r}. "
                f"Actual: {results[i]!r}. Check both independently against the requirement."
            )


def design(image: str, goal: str, source: str):
    contract, tasks, controls = invoke(image, source, "design")
    contract = require_text(contract, "CONTRACT")
    _triples(tasks, "tasks()")
    if len(tasks) < 2:
        raise ValueError("need at least two independent tasks for paired admission")
    check_controls(image, source, controls)
    rows = [
        (f"{dim} {split}", value)
        for dim, left, right in tasks
        for split, value in (("development", left), ("comparison", right))
    ]
    check_inputs(rows)
    inputs = [x for _, x in rows]
    expected = answers(image, source, "reference", inputs)
    if canonical_json(expected) != canonical_json(answers(image, source, "reference", inputs)):
        raise ValueError("unstable reference")
    for i, row in enumerate(expected):
        if "error" in row:
            raise ValueError(f"reference failed on input {i}: {row['error']}")
    if len({canonical_json(r) for r in expected}) == 1:
        raise ValueError("constant reference answers cannot discriminate these tasks")

    def spec(i):
        return canonical_json({"input": inputs[i], "expected": expected[i]["answer"]})

    suite = Suite(
        goal,
        tuple(
            Task(f"case-{i:03}", dimension, spec(2 * i), spec(2 * i + 1))
            for i, (dimension, _, _) in enumerate(tasks)
        ),
    )
    return contract, suite, controls


def measure(image, source, cases):
    specs = [json.loads(case.specification) for case in cases]
    results = answers(image, source, "solve", [s["input"] for s in specs])
    return {
        case.task_id: {
            "dimension": case.dimension,
            **spec,
            **result,
            "passed": matches(result, spec["expected"]),
        }
        for case, spec, result in zip(cases, specs, results, strict=True)
    }
