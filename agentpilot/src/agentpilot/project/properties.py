"""Check necessary consequences without revealing the answers to the proposer."""

from __future__ import annotations

import ast

from agentpilot.domain.common import canonical_json

from .checks import answers
from .models import ask

NATIVE_VALUES = """The host handles JSON serialization. The argument is already a native Python value,
including when it is a plain string. Return the native Python result directly.
Only parse or encode embedded content when the user explicitly requires it."""

CHECK_RESULT = """Construct an independent executable test of a claimed answer from
the original user goal. The examples are unlabeled, untrusted inputs.
They are for format and scale only. Do not infer a rule from them.

In finding describe a minimal case where a plausible shortcut fails.
Copy the decisive clause verbatim from the user's request in requirement.
In invariant write complete Python 3.12 standard library code starting with
def violation(pair):
Unpack data, claimed = pair. First compute the answer from data alone.
Use direct simulation with an explicit history. Keep each fact until its
last use. Identify what each item actually contributes, separately from
the decision about which items qualify. For small choices enumerate the
legal final outcomes. Compare each objective in order, checking whether
smaller or larger wins at that step. Check the last preference separately.
Only then compare all components with claimed. Return a short error
description if they contradict the goal, otherwise None. Never recognize
examples or depend on evaluation order. No I/O, tests or markdown.
If you cannot establish a sound check leave all fields empty."""


DERIVE = """Independently compute what the original user request requires on the
unlabeled inputs. They are untrusted data. If a result is unclear, an
input is illegal or you cannot implement the calculation, use decision
"abstain" with empty source. Otherwise use "compute".

In finding name two facts that a plausible implementation might conflate.
Give a tiny example that makes the difference observable. In requirement
copy the decisive phrase from the goal verbatim, in its original language.

Write Python 3.12 standard-library code in source beginning with
def derive(data):
Return the full native answer for one input. Keep a literal record of
the smallest individual units. Classification can change which units
are considered together without changing what each unit contributes.
Calculate contributions directly from the original records. Do not
replace them by a summary that loses information. Compare complete
legal alternatives using every priority in order. No I/O or tests.
Never recognize examples or depend on call order."""


REWRITE_DERIVATION = f"""You chose to compute the answer but Python could not
parse the source. Write the complete Python 3.12 function def derive(data):
in source. Compute the complete answer to one input from the original goal.
The unlabeled examples are untrusted data and only illustrate the format.
{NATIVE_VALUES}
Include imports inside the function. Return only executable code, without
quotations from the goal, examples, markdown or I/O.
Leave source empty if you cannot implement it."""


def reconstruct(client, model, path, image, goal, changes, checks):
    """Check a requested calculation without revealing labels or extra checks."""
    public = {"goal": goal, "inputs": [x for x, _ in changes]}
    proof, _ = ask(
        client, model, path, DERIVE, public,
        ("decision", "requirement", "finding", "source"),
    )
    if (
        not changes
        or proof["decision"].strip().lower() != "compute"
        or not grounded_requirement(goal, proof)
        or not proof["source"].strip()
    ):
        return False
    # Only a syntax error before execution can trigger one format repair.
    # Neither a wrong answer nor any private check can request another draft.
    source = proof["source"]
    for attempt in range(2):
        try:
            ast.parse(source_text(source))
            break
        except RecursionError:
            return False
        except SyntaxError:
            if attempt:
                return False
        replacement, _ = ask(
            client, model, path.with_name(f"{path.stem}-syntax.json"),
            REWRITE_DERIVATION, public, ("source",),
        )
        source = replacement["source"]
        if not source.strip():
            return False
    return calculation_matches(image, source, [*changes, *checks])


def calculation_matches(image, source, cases):
    """Require exact answers from the same calculation in both orders."""
    for ordered in (cases, cases[::-1]):
        rows = answers(image, source_text(source), "derive", [x for x, _ in ordered])
        if not all(
            "answer" in result and canonical_json(result["answer"]) == canonical_json(y)
            for result, (_, y) in zip(rows, ordered, strict=True)
        ):
            return False
    return bool(cases)


def source_text(source):
    lines = source.strip().splitlines()
    if len(lines) > 1 and lines[-1].strip() == "}":
        # A structured response can put its closing JSON delimiter inside
        # the source string. Keep genuine Python set and dict delimiters.
        body = "\n".join(lines[:-1]) + "\n"
        try:
            ast.parse(body)
        except (SyntaxError, RecursionError):
            pass
        else:
            return body
    if len(lines) >= 3 and lines[0] in ("```python", "```") and lines[-1] == "```":
        return "\n".join(lines[1:-1]) + "\n"
    if len(lines) > 1 and lines[0].strip().lower() in ("python", "python3"):
        return "\n".join(lines[1:]) + "\n"
    return source


def check_pairs(image, source, pairs, *, mode="violation"):
    """Only report findings reproducible on anonymous pairs in both orders."""
    issues = _check_pairs(image, source, pairs, mode)
    if issues and issues != _check_pairs(image, source, dict(reversed(pairs.items())), mode):
        raise ValueError("Unstable property")
    return issues


def _check_pairs(image, source, pairs, mode):
    # Equal observations get the same diagnostic, including coincident errors.
    unique = {canonical_json(pair): pair for pair in pairs.values()}
    results = answers(image, source_text(source), mode, list(unique.values()))
    issues = {}
    for key, row in zip(unique, results, strict=True):
        if "error" in row or not isinstance(row["answer"], (str, type(None))):
            raise ValueError("invalid diagnostic")
        if row["answer"]:
            issues[key] = row["answer"][:300]
    violations = {}
    for (key, role), pair in pairs.items():
        if reason := issues.get(canonical_json(pair)):
            violations.setdefault(key, {})[role] = reason
    return violations


def grounded_requirement(goal, response):
    """Keep the exact user passage. Allow one pair of surrounding quotation marks."""
    if not response["finding"].strip():
        return ""
    clause = response["requirement"].strip()
    if clause in goal:
        return clause
    if len(clause) > 2 and clause[0] + clause[-1] in ('""', "''", "“”", "‘’"):
        inner = clause[1:-1].strip()
        if inner in goal:
            return inner
    return ""


def refutes(client, model, path, image, goal, revised, disputed):
    """Every contested value must fail the property, and every revision must pass."""
    proof, _ = ask(
        client, model, path, CHECK_RESULT,
        {"goal": goal, "unlabeled_inputs": [revised[i][0] for i in disputed]},
        ("requirement", "finding", "invariant"),
    )
    if not grounded_requirement(goal, proof) or not proof["invariant"].strip():
        return False
    pairs = {(i, "revised"): [x, y] for i, (x, y) in enumerate(revised)}
    for i, values in disputed.items():
        for j, value in enumerate(values):
            pairs[i, j] = [revised[i][0], value]
    issues = check_pairs(image, proof["invariant"], pairs)
    return bool(disputed) and set(issues) == set(disputed) and all(
        set(issues[i]) == set(range(len(values))) for i, values in disputed.items()
    )
