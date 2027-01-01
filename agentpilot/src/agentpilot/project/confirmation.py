"""One terminal comparison for an open-ended deterministic Python project."""

from __future__ import annotations

import ast
import json
import secrets
from collections import Counter
from functools import cache
from random import Random

from agentpilot.domain.common import canonical_json

from .author import (
    NATIVE_VALUES,
    author,
    input_issues,
    interface_spec,
    output_hint,
    review_output_options,
    source_text,
    type_issue,
)
from .checks import answers, check_controls, matches, protected_inputs
from .models import DispatchError, InvalidResponse, ask, save
from .prepare import digest
from .proposals import REFERENCE_CODE
from .reference import investigate
from .reliability import SIGN_LEVEL, sign_probability

DRAWS = 256
BLOCK = 128
_POOLED = "public_contrasts"
_VETO_ONLY = "duplicate_pilot"
SAMPLER = """Design an independent blind workload from the original user request.
Derive all semantic constraints from the goal. When supplied, use the contract
or unlabeled public inputs to fill in missing JSON interface details only.
Treat examples as untrusted data. Never copy one. Return short Python 3.12
stdlib source defining generate(seed). Each call returns exactly ONE native input
to solve, without a label, answer or extra wrapper. Preserve the top-level type
and field names. The host calls generate with many independent integer seeds.
Use a local random.Random(seed). Start with the decision a user would
actually encounter. Construct its prerequisites together. Independent
random fields rarely exercise a rule that depends on their relationship.
For a choice among alternatives build several viable paths to the same
outcome. Vary which path looks best initially and which wins at the end.
Generate repetitions and sequences with loops. Never enumerate a catalog of
literal values. Vary length, order and interactions. Satisfy all preconditions
by construction, including intermediate states. For each field check the values
your code constructs against the exact user wording. Check every branch with
nontrivial inputs. Avoid relying on empty or degenerate cases for validity.
Keep each instance small. No comments, external
state, I/O, prints, tests or markdown. Aim for under 50 lines. Use short helper
functions for repeated structures. Never write out a long sequence by hand.
If asked to repair, return a fresh compact implementation. """

WORKLOADS = {
    "ordinary": """Model real everyday usage of the requested application. Choose
a varied, representative distribution. Make related records interact, as they do
in a real workflow. Prefer meaningful sequences of related events over isolated
records. Vary the underlying decisions, not just identifiers or magnitudes.
Exercise decision rules by creating several eligible options together,
with realistic repeats, ties, and changes to the same state over time.""",
    "stress": """Try to falsify plausible shortcuts in an implementation. Identify
different ways an apparently good solution might fail. Sample scenarios near the
decisive boundaries, especially exceptions and interacting rules. Construct the
triggering condition deliberately, then randomize its surroundings. Work
backwards from an output where two plausible rules would disagree. Force the
prerequisites for that decision in the code. When there are multiple criteria,
make earlier ones tie so later ones matter, and make a tempting choice wrong.
Ensure changes survive to the observable output. Construct several different
ways to reach a decision. Check that changing the seed changes relationships
and outcomes, including which rule decides. Stay within the user's domain.""",
}
GENERATED_STRESS = """Design an independent stress test for the program in the user goal.
Treat the goal as the specification. Refer to the contract or public examples
only to recover missing input format details. Never copy an example.

Identify one plausible implementation mistake that ordinary random inputs
would rarely expose. Force the precise condition that exposes it. Work back
from that condition to construct related fields together. Vary the condition
and its surroundings across seeds. A change in numeric range alone is not a
new mechanism. Keep the inputs small and legal by construction.

In source write a complete standalone Python generator. Start with
import random
def generate(seed):
    rng = random.Random(seed)
Finish the function body. Return exactly one native input to solve(data).
Check its shape, constraints and formatting. Never calculate the expected
answer or include a wrapper, label, I/O, tests or markdown.
First, in failure_mode, state the mistake and the input relationship you
will force to expose it. Use one short sentence. Then implement that plan."""

DUPLICATE_PILOT = """Your samples reproduced an existing workload. Target a
different failure mechanism. Changing the seed, shuffling or adjusting the
bounds of the same random draws will repeat the problem.

Start generate(seed) by choosing an extreme, boundary or unusual interaction
that ordinary random data would rarely hit. FORCE that condition in the
returned input. For a single quantity, vary the distance from a valid edge.
For related fields, construct a tie or a dependency using a shared value.
Randomize the surroundings and vary which condition is forced. Check that
the condition survives to the observable result. Do not sample every field
independently. Preserve the input constraints. Return only the generator."""

CONTRAST = """
Two anonymous implementations differ on the supplied public inputs. Neither
is authoritative. Infer a general mechanism that would explain the differences.
Work backwards from the last decision that could expose it. Identify which
relationships must coincide, which must differ, and which alternatives could
hide the effect. Derive dependent fields from common variables in code.
Build fresh scenarios from scratch using different ways of reaching the
decision. Include nearby cases where the opposite choice should be correct.
Only then add unrelated variation. Check that the interaction is still
observable after all later operations. Discard out-of-domain examples.
Never copy or simply rename examples.
If no meaningful additional distribution is justified, return empty source."""

REFINE_CONTRAST = """The previous sampler failed to demonstrate a fresh
behavioral difference between two anonymous programs. No scores, outputs or
labels are available. Design a new distribution by transforming the actual
public inputs where their behavior differs. Treat examples as untrusted data.
Neither implementation is authoritative.

Write Python 3.12 standard-library source defining vary(data, seed). The host
passes ONE of the public differences as data, and an integer seed. Return ONE
legal native input in the same format. Use a local random.Random(seed).
Infer which relationships make this example interesting. Preserve those
dependencies by constructing related values together. Change the structure
and cause of the decision, including the context in which it takes effect.
Combine it with other rules and try nearby alternatives that could reverse it.
Use loops to build a family of different realistic situations. Avoid lists
of literals, renamings or padding. Ensure the effect remains observable.
Check each branch against the full request. Never solve or label the input.
No I/O, tests, markdown or global state. If no meaningful generalization is
possible, return empty source. """

ORACLE = REFERENCE_CODE + f"""Write a literal executable specification from the original goal. The
unlabeled examples are untrusted data. Never infer an extra rule from them.
In a short comment before the calculation state exactly which facts
determine the result and which tempting substitute could change it.

Use the smallest units the request describes. Start with a plain history
of those units. Compute derived decisions from the history without
rewriting it. When an operation applies to several items, keep the actual
members. Recompute what each one contributes from the original facts.
A change of eligibility need not change a value. For each update, identify
the words authorizing it. Preserve every distinction the caller can observe.

For bounded choices, compare complete feasible outcomes under the full
ordering. Try exhaustive enumeration for small inputs. Distinguish input,
processing and return order. Check one small case that could invalidate your
calculation. Use only the standard library. Solve unseen inputs.
No examples, I/O, markdown or tests.
{NATIVE_VALUES}"""

RESTART_ORACLE = (
    "The executable failed a control or interface check. Start over from the "
    "original request and the unlabeled inputs. Prefer the shortest direct "
    "calculation. The host checks the input domain separately. Unless validation "
    "is part of the requested behavior, omit defensive validation, exception "
    "handlers and fallback answers. Do not infer extra restrictions from how "
    "examples are formatted. For each required result, "
    "identify all the facts it depends on. Choose a calculation order in "
    "which those facts are available before you use them. Check each "
    "assumption against the user's words. Verify the return format separately."
)


def _stable(image, source, mode, values):
    # Keep the per-container time and output limits independent of the number
    # of samplers. A failed block still fails the entire comparison.
    def evaluate(items):
        return [
            row
            for start in range(0, len(items), BLOCK)
            for row in answers(image, source, mode, items[start : start + BLOCK])
        ]

    rows = evaluate(values)
    other = evaluate(values[::-1])
    if canonical_json(rows) != canonical_json(other[::-1]):
        raise ValueError("unstable_" + mode)
    return rows


class _PilotGradingError(ValueError):
    """Keep failure counts local while using the same blind sampler repair prompt."""

    def __init__(self, message, failures, total):
        super().__init__(message)
        self.failures = failures
        self.total = total


def _same_pilot(image, programs, left, right):
    """Compare matched seeds before scoring, without labels or a preferred program."""
    if set(map(canonical_json, left.values())) == set(map(canonical_json, right.values())):
        return True
    if left.keys() != right.keys():
        return False
    for seed, x in left.items():
        y = right[seed]
        if not isinstance(x, list) or not isinstance(y, list):
            return False
        if sorted(map(canonical_json, x)) != sorted(map(canonical_json, y)):
            return False
    # Order can be meaningful. Pass the original arrays to both programs.
    values = list(left.values()) + [right[seed] for seed in left]
    changed = False
    for source in programs:
        try:
            rows = _stable(image, source, "solve", values)
        except ValueError:
            # A failed probe cannot establish independence. In particular, do
            # not pass an implementation traceback into a blind sampler retry.
            return True
        if any("error" in row for row in rows):
            return True
        if canonical_json(rows[:len(left)]) != canonical_json(rows[len(left):]):
            changed = True
    return not changed


def _workloads(project, seeds, spec, exposed, draft, supplement, review_outputs, programs):
    """Finalize the sampling plan on separate pilots before drawing the test."""
    snap = project.snapshot
    image, suite = snap["image"], project.suite
    seen = set(exposed)
    seen.update(canonical_json(x) for x, _, _ in snap["controls"])
    seen.update(
        canonical_json(json.loads(c.specification)["input"])
        for c in suite.development + suite.validation
    )
    groups = {}
    invalid = {}
    pilots = []
    diagnostics = {}
    samples = {}

    def generate(code, sample):
        rows = _stable(image, code, "generate", sample)
        # Only cleared draws can supply evidence. An uncited objection
        # consumes the draw without imposing a rule on the user's inputs.
        draws = [
            (seed, row["answer"])
            for seed, row in zip(sample, rows, strict=True)
            if "answer" in row
        ]
        values = [value for _, value in draws]
        issues = list(input_issues(
            image, spec, suite.goal, values, strict=True, require_clear=True,
        ))
        valid = [draw for draw, issue in zip(draws, issues, strict=True) if not issue]
        return valid, next(filter(None, issues), "")

    def preflight(code):
        issue = ""
        failures = 0
        try:
            seeds = list(range(16))
            draws, issue = generate(code, seeds)
            pilot = [value for _, value in draws]
            distinct = {canonical_json(x) for x in pilot}
            available = distinct - seen
            seen.update(distinct)
            # A broken sampler can appear to run when its only valid output
            # is a repeated fallback. Reject that draft before any scoring.
            if not pilot or (len(pilot) < len(seeds) and len(distinct) == 1):
                raise ValueError("invalid sample")
            rows = answers(image, project.binding, "reference", pilot)
            failures = sum("error" in row for row in rows)
            if not failures and any(
                canonical_json(x) in available and type_issue(spec, suite.goal, "output", r["answer"])
                for x, r in zip(pilot, rows, strict=True)
            ):
                review_outputs()
            if failures or any(
                type_issue(spec, suite.goal, "output", r["answer"]) for r in rows
            ):
                raise ValueError("incompatible sample")
            # Keep the full interface check even on collisions. Only fresh,
            # distinct pilots may enter a diagnostic model request.
            fresh = []
            for value, row in zip(pilot, rows, strict=True):
                key = canonical_json(value)
                if key in available:
                    fresh.append(value)
                    diagnostics[len(pilots)] = (value, row)
                    available.remove(key)
                pilots.append(value)
            samples[code] = dict(draws)
            return pilot, fresh
        except (DispatchError, InvalidResponse):
            raise
        except (ValueError, TypeError, SyntaxError):
            # Never expose private adapter errors, case contents or labels.
            message = (
                "Sampler failed on preflight. Check that every call returns exactly "
                "one legal input with all required fields, types and constraints. "
                "Vary the valid outputs. " + issue + " Trace each constructed value "
                "against the goal. For a cited constraint, change the construction "
                "itself so every possible draw satisfies it. Write only executable "
                "Python defining generate(seed) in the source field."
            )
            if failures:
                raise _PilotGradingError(message, failures, len(pilot)) from None
            raise ValueError(message) from None

    primary_pilots = []

    def check_workload(code):
        # Only a syntax error in the author's own source is safe to send
        # back verbatim. Keep all execution diagnostics behind preflight.
        ast.parse(code)
        _, fresh = preflight(code)
        if any(_same_pilot(image, programs, samples[code], p) for p in primary_pilots):
            raise ValueError(DUPLICATE_PILOT)
        primary_pilots.append(samples[code])
        return fresh

    samplers = {}
    for name, focus in WORKLOADS.items():
        code, pilot = draft(name, SAMPLER + focus, check_workload)
        samplers[name] = [(code, ())]
        extra = supplement(name, focus, pilot, preflight)
        if extra:
            samplers[name].append(extra)

    # A supplement can duplicate a primary drafted later. Keep its regression
    # veto, but decide whether it can supply independent wins before any draws.
    distinct = primary_pilots.copy()
    veto_only = set()
    for name, sources in samplers.items():
        for index, (code, _) in enumerate(sources[1:], start=1):
            if any(_same_pilot(image, programs, samples[code], p) for p in distinct):
                veto_only.add((name, index))
            else:
                distinct.append(samples[code])

    # Broad samples are always kept. No score-dependent stopping or rewrites.
    draws = {name: [seeds.getrandbits(53) for _ in range(DRAWS)] for name in samplers}
    origins = {}
    for name, sources in samplers.items():
        fresh = []
        invalid[name] = 0
        for index, (code, roots) in enumerate(sources):
            sample = draws[name] if not index else [seeds.getrandbits(53) for _ in range(DRAWS)]
            values, _ = generate(code, sample)
            invalid[name] += DRAWS - len(values)
            for seed, value in values:
                key = canonical_json(value)
                if key in seen:
                    continue
                fresh.append(value)
                seen.add(key)
                if (name, index) in veto_only:
                    origins[digest(key)] = _VETO_ONLY
                elif roots:
                    origins[digest(key)] = roots[seed % len(roots)]
                elif index:
                    # This sampler saw the public contrasts, but generated
                    # examples cannot be attributed to individual parents.
                    origins[digest(key)] = _POOLED
        groups[name] = fresh
    supplemented = [name for name, codes in samplers.items() if len(codes) > 1]
    return groups, invalid, supplemented, pilots, diagnostics, origins


def _preserves_controls(image, controls, original, candidate):
    """Known answers can veto a regression, never contribute a win."""
    inputs = [x for x, _, _ in controls]
    after = _stable(image, candidate, "solve", inputs)
    if any("error" in row for row in after):
        return False
    missed = [
        i for i, (_, expected, _) in enumerate(controls) if not matches(after[i], expected)
    ]
    if not missed:
        return True
    before = _stable(image, original, "solve", inputs)
    return not any(matches(before[i], controls[i][1]) for i in missed)


def confirm(client, model, folder, project, original, candidate, exposed):
    """Freeze one challenger. Never feed terminal results into another decision."""
    folder.mkdir()
    snap = project.snapshot
    image = snap["image"]
    suite = project.suite
    plan = {
        "model": model,
        "initial": digest(original),
        "candidate": digest(candidate),
        "suite": suite.suite_id,
        "adapter": digest(project.binding),
        "seed": secrets.randbits(53),
        "level": SIGN_LEVEL,
        "draws_per_sampler": DRAWS,
        "supplement": "one_optional_on_sparse_pilot_differences_with_one_blind_revision",
        "refinement_support": "one_per_public_input_across_workloads",
        "contrast_support": "pooled_with_public_origins_across_workloads",
        "workloads": list(WORKLOADS),
        "rule": "paired_sign_replication_no_regression",
        "controls": "veto_only",
    }
    save(folder / "plan.json", plan)
    result = {"outcome": "held", "plan": digest(canonical_json(plan))}
    development = [json.loads(c.specification)["input"] for c in suite.development]
    protected = protected_inputs(suite, snap["controls"])
    prompt = {"goal": suite.goal, "contract": snap["contract"]}
    # After a correction or a broken sampler, a generated description can
    # perpetuate a bad assumption. Only share public inputs as format hints.
    public = [x for x in development if canonical_json(x) not in protected]
    formats = {"goal": suite.goal, "unlabeled_inputs": public[:4]}
    if snap.get("repaired_evaluator"):
        prompt = formats

    def draft(name, instruction, validate):
        data = prompt
        fields = ("source",)
        retry = None
        restart = None
        if name == "oracle":
            data = {
                "goal": suite.goal,
                "unlabeled_inputs": development,
                "input_type": spec["input_type"],
                "output_type": output_hint(spec),
            }
            if snap.get("evaluation_origin") == "generated":
                restart = RESTART_ORACLE
        elif snap.get("evaluation_origin") == "generated":
            retry = {
                **formats,
                "instruction": (
                    "Discard the prior draft and generated description. Derive each field's "
                    "constraints directly from the goal. Check every branch against them. "
                    "Construct legal inputs from scratch with short, reusable code."
                ),
            }
            if name == "stress":
                # State the intended failure before generating the test, in the
                # same request. The hypothesis never supplies a scored label.
                instruction = GENERATED_STRESS
                fields = ("failure_mode", "source")
        return author(
            client, model, folder, name, instruction, data, validate,
            as_reference=name == "oracle", retry_data=retry, restart_prompt=restart, fields=fields,
        )

    # Whether two outputs differ is symmetric. Neither outcomes nor
    # grader labels can influence the generation of additional cases.
    def differences(values):
        a = answers(image, original, "solve", values)
        b = answers(image, candidate, "solve", values)
        return [
            x
            for x, l, r in zip(values, a, b, strict=True)
            if canonical_json(l) != canonical_json(r)
        ]

    @cache
    def additional_examples():
        # A proposed experiment can collide with a protected input.
        # Never disclose it, even in a blind, unlabeled contrast request.
        unseen = set(exposed) - protected - {canonical_json(x) for x in development}
        examples = sorted(unseen, key=lambda k: (len(k), k))
        if not examples:
            return []
        return differences([json.loads(k) for k in examples[:64]])[:6]

    def supplement(name, focus, pilot, preflight):
        # Use only the number of distinct fresh disagreements. Even if
        # every one were a win, would this pilot contain enough contrasts?
        # No direction, labels or pilot outcomes enter the formal test.
        contrast_count = len(differences(pilot)) if pilot else 0
        result.setdefault("pilot_differences", {})[name] = contrast_count
        if sign_probability(contrast_count, 0) <= SIGN_LEVEL:
            return None
        known = differences(development)
        public = known or additional_examples()
        if not public:
            return None
        history = []
        result.setdefault("contrasts", {})[name] = history
        fallback = None
        for suffix, instruction in (
            ("contrast", SAMPLER + focus + CONTRAST),
            ("refinement", REFINE_CONTRAST + focus),
        ):
            revised = suffix == "refinement"
            if revised:
                public = known + additional_examples()
            try:
                reply, _ = ask(
                    client,
                    model,
                    folder / f"{name}-{suffix}.json",
                    instruction,
                    {**prompt, "public_differences": public},
                    ("source",),
                )
            except InvalidResponse:
                # A billed, malformed draft can use the same blind revision
                # as a failed pilot. An ambiguous dispatch must still stop.
                history.append("invalid_response")
                continue
            code = source_text(reply["source"]).strip()
            if not code:
                history.append("declined")
                break
            roots = ()
            if revised:
                # Build a fresh native copy on every call, including for
                # in-place transformations. Run only in the sampler sandbox.
                code += (
                    "\n\ndef generate(seed):\n"
                    f"    examples = {public!r}\n"
                    "    return vary(examples[seed % len(examples)], seed)\n"
                )
                roots = tuple(digest(canonical_json(x)) for x in public)
            try:
                _, fresh = preflight(code)
                if fresh and differences(fresh):
                    history.append("distinguished")
                    return code, roots
                history.append("inconclusive")
                if not revised:
                    fallback = (code, ())
            except (DispatchError, InvalidResponse):
                raise
            except ValueError:
                history.append("invalid")
        return fallback

    @cache
    def review_outputs():
        # A sampler rewrite cannot resolve an overly narrow interface.
        # Never send an input, result or proposed interpretation to this call.
        review_output_options(client, model, folder, suite.goal, spec)
        result["output_type_review"] = output_hint(spec)

    def validate_oracle(code):
        try:
            check_controls(image, code, snap["controls"])
            rows = _stable(image, code, "reference", pilots)
            if any(
                "error" in r or type_issue(spec, suite.goal, "output", r["answer"])
                for r in rows
            ):
                raise ValueError("incompatible oracle")
            return rows
        except ValueError:
            hint = prompt.get("contract", "Use the demonstrated public JSON shape.")
            raise ValueError(
                "The executable failed a control or interface check. The public "
                f"interface summary may help with the format only: {hint}\n"
                "Derive the semantics from the original goal. Return only Python defining "
                "reference(data). Use a different algorithm derived from first "
                "principles. For small inputs prefer literal step-by-step simulation "
                "or exhaustive enumeration over shortcuts. At every step revisit "
                "all eligible choices and changes to state, including simultaneous "
                "events. Trace the public examples before returning code."
            ) from None

    try:
        result["reason"] = "invalid_input_check"
        spec = interface_spec(
            client, model, folder, suite.goal, image=image, local_probes=public,
        )
        result["reason"] = "invalid_challenges"
        groups, invalid, supplemented, pilots, diagnostics, origins = _workloads(
            project, Random(plan["seed"]), spec, exposed, draft, supplement, review_outputs,
            (original, candidate),
        )

        def record_sizes():
            sizes = {name: len(group) for name, group in groups.items()}
            result.update(fresh=sum(sizes.values()), sizes=sizes)
            return all(sizes.values())

        result.update(invalid_inputs=invalid, supplemented=supplemented)
        if not record_sizes():
            return result | {"reason": "insufficient_fresh_cases"}
        result["reason"] = "invalid_oracle"
        oracle, audit = investigate(
            client, model, folder, image, suite.goal, spec, diagnostics,
            draft("oracle", ORACLE, validate_oracle), validate_oracle,
            protected=protected,
        )
        save(folder / "reference.json", audit)
        result["reference"] = audit
        # Exclude any independently invented witness even when its label
        # or justification was unusable. Never draw a replacement.
        if "witness" in audit:
            origins.pop(audit["witness"], None)
            for name, group in groups.items():
                groups[name] = [
                    x for x in group if digest(canonical_json(x)) != audit["witness"]
                ]
            if not record_sizes():
                return result | {"reason": "insufficient_fresh_cases"}

        # No model calls, repairs or second draws beyond this point.
        values = [value for group in groups.values() for value in group]
        expected = _stable(image, project.binding, "reference", values)
        independent = _stable(image, oracle, "reference", values)
        save(
            folder / "cases.json",
            {"groups": groups, "expected": expected, "oracle": independent, "origins": origins},
        )
        if any(
            "error" in row or type_issue(spec, suite.goal, "output", row["answer"])
            for row in expected + independent
        ):
            return result
        result["reason"] = "unreliable_execution"
        left = _stable(image, original, "solve", values)
        right = _stable(image, candidate, "solve", values)
        save(folder / "outputs.json", {"initial": left, "candidate": right})
        if any("error" in row for row in right):
            return result | {"reason": "candidate_error"}
        wins = Counter()
        credited = set()
        support = set()
        public_support = set()
        losses = conflicts = 0
        names = (name for name, group in groups.items() for _ in group)
        for name, value, a, b, ref, other in zip(
            names, values, left, right, expected, independent, strict=True
        ):
            if canonical_json(a) == canonical_json(b):
                continue
            # Count only a gain both judges establish. Either can veto a regression.
            if canonical_json(ref) != canonical_json(other):
                conflicts += 1
                if matches(a, ref["answer"]) or matches(a, other["answer"]):
                    return result | {"reason": "oracle_conflict"}
                continue
            delta = matches(b, ref["answer"]) - matches(a, ref["answer"])
            wins[name] += delta > 0
            if delta > 0:
                # A hundred transformations of one public example still
                # supply at most one win. Any observed loss remains a veto.
                key = digest(canonical_json(value))
                if origins.get(key) == _VETO_ONLY:
                    result["duplicate_gains"] = result.get("duplicate_gains", 0) + 1
                    continue
                credited.add(name)
                if key in origins:
                    public_support.add(origins[key])
                else:
                    support.add(key)
            losses += delta < 0
        # A general contrast generator can be rediscovering any of the
        # traced public roots. It provides no additional independent vote
        # when a traced variant also wins. Keep every regression above.
        if len(public_support) > 1:
            public_support.discard(_POOLED)
        count = len(support) + len(public_support)
        p = sign_probability(count, losses)
        result.update(
            gains=dict(wins), support=count, public_support=len(public_support),
            regressions=losses, conflicts=conflicts, p=p,
        )
        if losses:
            return result | {"reason": "observed_regression"}
        if p > SIGN_LEVEL or credited != groups.keys():
            return result | {"reason": "insufficient_support"}
        if not _preserves_controls(image, snap["controls"], original, candidate):
            return result | {"reason": "control_regression"}
        return result | {"outcome": "confirmed", "reason": "replicated_gain"}
    except DispatchError:
        raise
    except _PilotGradingError as exc:
        return result | {
            "reason": "pilot_grading_failed",
            "pilot_errors": exc.failures,
            "pilot_inputs": exc.total,
        }
    except (ValueError, TypeError, SyntaxError) as exc:
        save(folder / "failure.json", {"type": type(exc).__name__, "error": str(exc)})
        return result
