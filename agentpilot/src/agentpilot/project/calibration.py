"""Test proposed changes privately. Only verified checks can start a new run."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat

from agentpilot.domain.common import canonical_json
from agentpilot.evaluation.open_ended import Suite, calibrate_evaluation

from .author import (
    NATIVE_VALUES,
    author,
    input_issues,
    interface_issues,
    interface_spec,
    transform_cases,
)
from .checks import (
    answers,
    check_controls,
    check_inputs,
    design,
    matches,
    measure,
    protected_inputs,
)
from .coverage import anonymous_contrast, compare
from .models import DispatchError, ask, save
from .properties import calculation_matches, grounded_requirement, reconstruct
from .proposals import (
    ADJUDICATE,
    CONFIRM,
    MUTANT,
    PAIR,
    RECONSIDER,
    RECONSIDER_LOCAL,
    REGRESSION,
    REVIEW,
    SIMULATE,
    WITNESS,
    Proposal,
)
from .repository import functions


class Rejected(ValueError):
    """Keep the active evaluation. Only public diagnostics can go to the proposer."""


@dataclass(frozen=True)
class Revision:
    binding: str
    suite: Suite
    changed_answers: int
    evaluator_changed: bool
    evidence: str
    shared_errors: int = 0


def inputs(suite):
    return [
        [
            task.dimension,
            json.loads(task.development)["input"],
            json.loads(task.validation)["input"],
        ]
        for task in suite.tasks
    ]


def build_binding(reference, contract, controls, pairs):
    # The trusted host binds frozen data. The reference author has no way to choose it.
    return (
        reference.rstrip()
        + "\n\nCONTRACT = "
        + repr(contract)
        + "\n\ndef controls():\n    return "
        + pformat(controls, width=100)
        + "\n\ndef tasks():\n    return "
        + pformat(pairs, width=100)
        + "\n"
    )


def labels(suite):
    return [
        json.loads(c.specification)["expected"]
        for c in suite.development + suite.validation
    ]


@dataclass
class Calibration:
    client: object
    model: str
    folder: Path
    image: str
    contract: str
    suite: Suite
    controls: list
    binding: str
    program: str
    mode: str
    exposed: set[str] = field(default_factory=set)
    coverage: tuple = ()
    repaired: bool = False
    simulation: str | None = field(default=None, init=False)
    simulation_failed: bool = field(default=False, init=False)
    shortcut: str | None = field(default=None, init=False)
    unresolved: dict = field(default_factory=dict, init=False)
    withdrawal: str = field(default="", init=False)

    @property
    def public(self):
        if self.repaired:
            return {"goal": self.suite.goal}
        return {"goal": self.suite.goal, "contract": self.contract}

    def request(self, role, prompt, data, fields):
        reply, _ = ask(
            self.client,
            self.model,
            self.folder / (role + ".json"),
            prompt,
            {**self.public, **data},
            fields,
        )
        return reply

    def witness(self, role, prompt, requirement, examples=()):
        # Neither the observed answers nor hidden inputs go into implementation prompts.
        def validate(source):
            public_input = json.loads(self.suite.development[0].specification)["input"]
            (row,) = answers(self.image, source, "reference", [public_input])
            if "error" in row:
                raise ValueError(
                    "The generated reference cannot run on a development input."
                )
            try:
                check_controls(self.image, source, self.controls)
            except ValueError:
                raise ValueError(
                    "The implementation failed a control. Re-derive the result from "
                    "the original request using a different representation. Verify "
                    "the final output format and all exceptions."
                ) from None
            return source

        # The generated interface summary may itself prescribe the faulty
        # algorithm. Keep independent checks grounded in the original request.
        spec = self.public if role == "witness" else {"goal": self.suite.goal}
        _, source = author(
            self.client,
            self.model,
            self.folder,
            role,
            prompt + "\n" + NATIVE_VALUES,
            {
                **spec,
                "highlighted_clause": requirement,
                "unlabeled_inputs": examples,
            },
            validate,
            as_reference=True,
        )
        return source

    def test_shortcut(self, experiment, development):
        """Run a disposable hypothesis only on public inputs, before private pairing."""
        source = experiment.pop("shortcut_source", None)
        if not source or self.mode not in ("tasks", "both"):
            return
        experiment["shortcut"] = "invalid"
        try:
            functions(source)
            trials = experiment.get("trials", {})
            inputs = [row["input"] for row in development.values()]
            inputs.extend(t["prediction"]["input"] for t in trials.values())
            rows = answers(self.image, source, "solve", inputs)
            if any("error" in r for r in rows):
                return
            if any(
                not matches(r, d["expected"])
                for r, d in zip(rows[:len(development)], development.values(), strict=True)
            ):
                experiment["shortcut"] = "already_detected"
                return
            for trial, row in zip(trials.values(), rows[len(development):], strict=True):
                trial["shortcut"] = row
            experiment["shortcut"] = "survived_development"
            self.shortcut = source
        except (ValueError, SyntaxError, TypeError):
            return

    def simulate(self, experiment, *, explore=False, development=None):
        """Obtain a blind implementation before interpreting suspicious agreement."""
        trials = {
            k: t
            for k, t in experiment.get("trials", {}).items()
            if "simulation" not in t
        }
        sweep = self.coverage if explore else ()
        if (
            self.simulation_failed
            or not (trials or sweep or development)
            or (
                not sweep
                and not self.simulation
                and not experiment.get("simulate")
                and not experiment.get("violations")
                and not any(
                    not matches(t["grader"], t["prediction"]["expected"])
                    or canonical_json(t["program"]) != canonical_json(t["grader"])
                    or (
                        "alternative" in t
                        and canonical_json(t["alternative"])
                        != canonical_json(t["grader"])
                    )
                    for t in trials.values()
                )
            )
        ):
            return
        examples = [row["prediction"]["input"] for row in trials.values()]
        try:
            source = self.simulation or self.witness(
                "simulation", SIMULATE, experiment.get("requirement", ""),
                examples + [x for _, x in sweep[:4]]
                or [row["input"] for row in (development or {}).values()][:4],
            )
            results = answers(self.image, source, "reference", examples) if examples else []
        except DispatchError:
            raise
        except (ValueError, SyntaxError, TypeError) as exc:
            self.simulation_failed = True
            save(self.folder / "simulation-error.json", {"type": type(exc).__name__})
            return
        self.simulation = source
        for trial, result in zip(trials.values(), results, strict=True):
            trial["simulation"] = result
        if development:
            # Run the same blind code on scored examples. A failed experiment
            # cannot suppress other observations or rewrite recorded labels.
            try:
                rows = answers(
                    self.image, source, "reference", [d["input"] for d in development.values()]
                )
                experiment["development_simulation"] = {
                    key: row for (key, d), row in zip(development.items(), rows, strict=True)
                    if "answer" in row and (not d["passed"] or not matches(row, d["expected"]))
                }
            except (ValueError, TypeError, SyntaxError) as exc:
                save(self.folder / "development-error.json", {"type": type(exc).__name__})
        if sweep:
            try:
                compare(
                    self.image, sweep, self.program, self.binding, source, experiment,
                    shortcut=self.shortcut,
                )
            except (ValueError, TypeError, SyntaxError) as exc:
                save(self.folder / "coverage-error.json", {"type": type(exc).__name__})

    def pair(self, fresh, *, spec=None):
        if not fresh:
            return []
        # Keep the description and the value in distinct fields. An unlabeled
        # two-element list is easy to misread as a request for another caption.
        cases = {
            f"case_{i}": {"dimension": p["dimension"], "input": p["input"]}
            for i, p in enumerate(fresh)
        }
        seen = {
            canonical_json(json.loads(c.specification)["input"])
            for c in self.suite.development
        }
        seen.update(canonical_json(p["input"]) for p in fresh)
        seen.update(self.exposed)
        # Repair syntax and public collisions before measuring anything. Never
        # use execution, existing hidden inputs or outcomes as author feedback.
        pending = dict(cases)
        values = {}
        errors = {}
        for role in ("comparison", "comparison-retry"):
            text = [k for k, case in pending.items() if isinstance(case["input"], str)]
            data = {"development": pending, "text_fields": text}
            if errors:
                data["errors"] = errors
            reply = self.request(role, PAIR, data, tuple(pending))
            errors = {}
            for key, raw in reply.items():
                try:
                    value = raw if key in text else json.loads(raw, strict=False)
                    encoded = canonical_json(value)
                except ValueError:
                    errors[key] = "Encode the input value as JSON. Omit the description."
                    continue
                if encoded in seen:
                    errors[key] = "Repeated input. Use a different scenario."
                    continue
                values[key] = value
                seen.add(encoded)
                del pending[key]
            if not pending:
                break
        if pending:
            variants = transform_cases(
                self.client, self.model, self.folder, self.image, self.public, pending,
                seen=seen, spec=spec,
            )
            if not variants:
                raise Rejected("The comparison author could not produce distinct, valid inputs.")
            values.update((k, row["answer"]) for k, row in zip(pending, variants, strict=True))
        return [
            [case["dimension"], case["input"], values[k]]
            for k, case in cases.items()
        ]

    def audit_targets(self, proposal):
        public = proposal.audit or [
            (case.dimension, json.loads(case.specification)["input"])
            for case in self.suite.development
        ]
        unique = {canonical_json(x): (dim, x) for dim, x in public}
        examples = [x for _, x in unique.values()]
        observed = answers(self.image, self.binding, "reference", examples)

        def sources():
            if self.simulation:
                yield self.simulation
            yield self.witness("audit", WITNESS, proposal.requirement, examples)

        reproduced = True
        for source in sources():
            rows = answers(self.image, source, "reference", examples)
            probes = [
                {"dimension": dim, "input": x, "expected": r["answer"]}
                for (dim, x), before, r in zip(
                    unique.values(), observed, rows, strict=True
                )
                if "answer" in r and not matches(before, r["answer"])
            ]
            if probes:
                return source, probes
            reproduced &= all("answer" in row for row in rows)
        if not reproduced:
            raise Rejected("Independent execution could not verify every public target.")
        # A local objection can be withdrawn only after the audit covered
        # every named development input. Invalid IDs never qualify as global.
        if proposal.audit and (proposal.explicit_global_hold or proposal.disputed):
            self.withdrawal = self.reconsider(proposal, examples, observed, source)
        raise Rejected("Independent execution reproduced the public targets.")

    def reconsider(self, proposal, examples, observed, independent):
        """A reproduced answer alone cannot lift a hold or change an evaluation."""
        protected = protected_inputs(self.suite, self.controls)
        if any(canonical_json(x) in protected for x in examples):
            return ""
        try:
            if proposal.disputed:
                return self._reconsider_local(proposal, examples, observed)
            cases = {f"case_{i}": x for i, x in enumerate(examples)}
            response, _ = ask(
                self.client, self.model, self.folder / "reconsider.json", RECONSIDER,
                {
                    "goal": self.suite.goal, "concern": proposal.reason,
                    "independent_specification": independent, "cases": cases,
                },
                ("trust", "requirement", "finding", *cases),
            )
            clause = response["requirement"].strip()
            if (
                response["trust"].strip() == "use"
                and clause and clause in self.suite.goal
                and all(
                    matches(row, json.loads(response[k]))
                    for k, row in zip(cases, observed, strict=True)
                )
            ):
                return response["finding"].strip()
        except DispatchError:
            raise
        except (TypeError, ValueError):
            pass
        return ""

    def _reconsider_local(self, proposal, examples, observed):
        """Check the full objection without sharing an implementation or controls."""
        audited = {canonical_json(x) for x in examples}
        covered = {
            case.task_id for case in self.suite.development
            if canonical_json(json.loads(case.specification)["input"]) in audited
        }
        if not covered.issuperset(proposal.disputed):
            return ""
        response, _ = ask(
            self.client, self.model, self.folder / "reconsider.json", RECONSIDER_LOCAL,
            {"goal": self.suite.goal, "concern": proposal.reason, "inputs": examples},
            ("trust", "requirement", "finding", "source"),
        )
        if (
            response["trust"].strip().lower() not in ("use", "withdraw")
            or not grounded_requirement(self.suite.goal, response)
            or not response["source"].strip()
        ):
            return ""
        checks = [(x, row["answer"]) for x, row in zip(examples, observed, strict=True)]
        checks.extend((x, y) for x, y, _ in self.controls)
        if calculation_matches(self.image, response["source"], checks):
            return response["finding"].strip()
        return ""

    def review_corrections(self, updated):
        """Blindly reconstruct every changed public target, including incidental changes."""
        specs = [json.loads(c.specification) for c in updated.development]
        old = answers(
            self.image, self.binding, "reference", [s["input"] for s in specs]
        )
        changes, previous = [], []
        checks = [(x, y) for x, y, _ in self.controls]
        for spec, prior in zip(specs, old, strict=True):
            pair = (spec["input"], spec["expected"])
            if matches(prior, spec["expected"]):
                checks.append(pair)
            else:
                changes.append(pair)
                previous.append(prior)
        if not changes:
            return 0
        if not reconstruct(
            self.client, self.model, self.folder / "derivation.json",
            self.image, self.suite.goal, changes, checks,
        ):
            raise Rejected("Blind calculation could not establish every public correction.")
        results = answers(self.image, self.program, "solve", [x for x, _ in changes])
        return sum(
            "answer" in prior and matches(row, prior["answer"])
            for row, prior in zip(results, previous, strict=True)
        )

    def confirm_repair(self, independent, requirement, examples, expected):
        """Reproduce a proposed fix beyond its selected examples before pairing."""
        selected = {canonical_json(x) for x in examples}
        additional = [x for _, x in self.coverage if canonical_json(x) not in selected]
        values = examples + additional
        observed = []
        context = examples + additional[:4]
        predictions = []
        for role, prompt in (
            (None, None),
            ("confirmation", CONFIRM),
            ("adjudication", ADJUDICATE),
        ):
            source = independent if role is None else self.witness(
                role, prompt, requirement, context
            )
            rows = answers(self.image, source, "reference", values)
            predictions.append(rows)
            if role == "confirmation":
                # Even a failed prediction can locate a different public edge case.
                # Send only the inputs. Keep every output in the agreement check.
                n = len(examples)
                contrasts = [
                    x for x, left, right in zip(
                        additional, predictions[0][n:], rows[n:], strict=True
                    )
                    if canonical_json(left) != canonical_json(right)
                ]
                context = examples + (contrasts or additional)[:4]
            if canonical_json(rows[:len(examples)]) != canonical_json(expected):
                continue
            if any("error" in row for row in rows):
                continue
            for earlier, prior in observed:
                if canonical_json(rows) == canonical_json(prior):
                    return earlier, source
            observed.append((source, rows))
        self.unresolved = anonymous_contrast(
            values, predictions, protected_inputs(self.suite, self.controls)
        )
        raise Rejected("The proposed grader repair lacks independent confirmation.")

    def screen_public(self, fresh):
        """Discard invalid public drafts before generating any private comparison."""
        values = [p["input"] for p in fresh]
        spec = interface_spec(
            self.client, self.model, self.folder, self.suite.goal,
            proposed_inputs=values, image=self.image,
        )
        issues = interface_issues(
            self.image, spec, self.suite.goal, values,
            [{"answer": p["expected"]} for p in fresh],
            require_clear=True,
        )
        invalid = {canonical_json(x) for x, issue in zip(values, issues, strict=True) if issue}
        if self.coverage:
            # This check sees concrete, unlabeled examples. It can identify a
            # precondition the first, goal-only check missed elsewhere too.
            checks = input_issues(
                self.image, spec, self.suite.goal, [x for _, x in self.coverage],
                require_clear=True,
            )
            self.coverage = tuple(
                case for case, issue in zip(self.coverage, checks, strict=True)
                if not issue and canonical_json(case[1]) not in invalid
            )
        return spec, invalid

    def verify(self, proposal: Proposal):
        independent = None
        probes = proposal.probes
        if not probes and proposal.action == "repair_evaluator":
            independent, probes = self.audit_targets(proposal)
        # Separate experiments can independently rediscover the same example.
        # It is one observation even if its descriptions differ.
        distinct = {}
        for probe in probes:
            prior = distinct.setdefault(canonical_json(probe["input"]), probe)
            if canonical_json(prior["expected"]) != canonical_json(probe["expected"]):
                raise Rejected("The same public input has conflicting proposed answers.")
        known = inputs(self.suite)
        old_dev = {canonical_json(x) for _, x, _ in known}
        if (distinct.keys() - old_dev) & protected_inputs(self.suite, self.controls):
            raise Rejected("The proposed experiment is unavailable.")
        drafts = {f"case_{i}": p for i, p in enumerate(distinct.values())}
        review = self.request(
            "review",
            REVIEW,
            {
                "checks": drafts,
                "coverage": [
                    {
                        "dimension": c.dimension,
                        "input": json.loads(c.specification)["input"],
                    }
                    for c in self.suite.development
                ],
            },
            tuple(drafts),
        )
        probes = [
            probe
            for key, probe in drafts.items()
            if review[key].strip().lower() == "accept"
        ]
        if not probes:
            raise Rejected(
                "Development review declined the probes. "
                + " ".join(review.values())[:1200]
            )
        examples = [p["input"] for p in probes]
        # The pre-decision simulation can serve as a witness only for answers
        # it actually corroborates. Otherwise use the ordinary blind audit.
        if independent is None and self.simulation:
            rows = answers(self.image, self.simulation, "reference", examples)
            if all(
                matches(r, p["expected"]) for p, r in zip(probes, rows, strict=True)
            ):
                independent = self.simulation
        independent = independent or self.witness(
            "witness", WITNESS, proposal.requirement, examples
        )
        predictions = answers(self.image, independent, "reference", examples)
        probes = [
            p
            for p, r in zip(probes, predictions, strict=True)
            if matches(r, p["expected"])
        ]
        if not probes:
            raise Rejected(
                "Independent execution disagreed with the proposed development answers."
            )
        fresh = [p for p in probes if canonical_json(p["input"]) not in old_dev]
        if self.mode == "evaluator":
            fresh = []
        check_inputs(
            [(d, x) for d, a, b in known for x in (a, b)]
            + [(p["dimension"], p["input"]) for p in fresh]
        )
        examples = [p["input"] for p in probes]
        observed = answers(self.image, self.binding, "reference", examples)
        disputed = {
            canonical_json(p["input"])
            for p, row in zip(probes, observed, strict=True)
            if not matches(row, p["expected"])
        }
        repair = bool(disputed)
        if repair and self.mode == "tasks":
            raise Rejected(
                "The supplied evaluator disagrees with the probes and is locked."
            )
        if not repair and proposal.action == "repair_evaluator":
            raise Rejected("The proposed correction agrees with the active grader.")
        if not repair and not fresh:
            raise Rejected(
                "The probes reproduce the current answers without extending coverage."
            )

        if repair:
            # A real correction must not smuggle in unrelated task changes.
            fresh = [p for p in fresh if canonical_json(p["input"]) in disputed]
        spec = None
        if fresh:
            spec, invalid = self.screen_public(fresh)
            fresh = [p for p in fresh if canonical_json(p["input"]) not in invalid]
            probes = [p for p in probes if canonical_json(p["input"]) not in invalid]
            if (repair and disputed.issubset(invalid)) or (not repair and not fresh):
                raise Rejected("The proposed changes failed independent input or output checks.")

        mutant = None
        if repair:
            reference, check = self.confirm_repair(
                independent, proposal.requirement, [p["input"] for p in probes],
                [{"answer": p["expected"]} for p in probes],
            )
        else:
            reference, check = self.binding, independent
            # Settle the hypothesis on public evidence before drawing a private pair.
            # Direct failures and regression challenges need different controls.
            rows = answers(
                self.image, self.program, "solve", [p["input"] for p in fresh]
            )
            misses = [
                p
                for p, r in zip(fresh, rows, strict=True)
                if not matches(r, p["expected"])
            ]
            if misses:
                fresh = misses
            else:
                mutant, fresh = self.challenge(prior=self.suite, fresh=fresh)
        pairs = known + self.pair(fresh, spec=spec)
        binding = build_binding(reference, self.contract, self.controls, pairs)
        contract, updated, controls = design(self.image, self.suite.goal, binding)
        if (
            contract != self.contract
            or canonical_json(controls) != canonical_json(self.controls)
            or canonical_json(inputs(updated)) != canonical_json(pairs)
        ):
            raise Rejected(
                "The reference changed the public contract or frozen inputs."
            )
        n = len(known)
        prior = Suite(self.suite.goal, updated.tasks[:n])
        changed = sum(
            canonical_json(x) != canonical_json(y)
            for x, y in zip(labels(self.suite), labels(prior), strict=True)
        )
        if changed and not repair:
            raise Rejected("Existing answers changed without a confirmed defect.")
        extra = updated.tasks[n:]
        if extra:
            # Check the bound results and every private input as a single unit.
            # Never select, replace or retry a pair after a private verdict.
            additions = Suite(self.suite.goal, extra)
            cases = additions.development + additions.validation
            if any(interface_issues(
                self.image, spec, self.suite.goal,
                [json.loads(c.specification)["input"] for c in cases],
                [{"answer": y} for y in labels(additions)],
                require_clear=True,
            )):
                raise Rejected("The new pairs failed independent input or output checks.")
        # Check all changed behavior including private examples locally. A private
        # disagreement cannot trigger a rewrite using the private input or answer.
        cases = updated.tasks if repair else extra
        if cases:
            audit = Suite(self.suite.goal, cases)
            values = [
                json.loads(c.specification)["input"]
                for c in audit.development + audit.validation
            ]
            results = answers(self.image, check, "reference", values)
            if not all(
                matches(r, y) for r, y in zip(results, labels(audit), strict=True)
            ):
                raise Rejected(
                    "Independent verification of the revised evaluation failed."
                )
        shared_errors = 0
        if repair:
            if updated == self.suite:
                raise Rejected("There is no change to a scored answer or input.")
            evidence = "confirmed_reference_error"
            shared_errors = self.review_corrections(updated)
        else:
            evidence = self.discriminate(prior, extra, mutant)
        return Revision(binding, updated, changed, repair, evidence, shared_errors)

    def challenge(self, prior, fresh):
        # Otherwise require an executable negative control that the old checks miss.
        # This control never enters the Git repository, policy or program archive.
        if self.shortcut:
            exposed = self.exposes(self.shortcut, fresh)
            if exposed:
                return self.shortcut, exposed
        mutant, _ = author(
            self.client,
            self.model,
            self.folder,
            "challenge",
            MUTANT,
            {
                **self.public,
                "source": self.program,
                "probe_inputs": [[p["dimension"], p["input"]] for p in fresh],
                "development": [
                    json.loads(case.specification) for case in prior.development
                ],
            },
            functions,
        )
        exposed = self.exposes(mutant, fresh)
        if not exposed:
            raise Rejected(
                "The proposed development inputs could not expose a plausible shortcut."
            )
        return mutant, exposed

    def exposes(self, mutant, fresh):
        outcomes = answers(self.image, mutant, "solve", [p["input"] for p in fresh])
        return [
            p for p, row in zip(fresh, outcomes, strict=True)
            if "answer" in row and not matches(row, p["expected"])
        ]

    def discriminate(self, prior, extra, mutant):
        # The real program is allowed to fail a new task even before saturation.
        addition = Suite(prior.goal, extra)
        development = measure(self.image, self.program, addition.development)
        if all(not row["passed"] for row in development.values()):
            comparison = measure(self.image, self.program, addition.validation)
            if all(not row["passed"] for row in comparison.values()):
                return "confirmed_program_gap"
            raise Rejected("The new paired checks lack corroborating evidence.")

        if mutant is None:
            raise Rejected("Development measurements did not reproduce.")
        challenge = Challenge(self, mutant, addition)
        result = calibrate_evaluation(prior.goal, "reference", challenge, suite=prior)
        save(self.folder / "challenge-result.json", result.attempts)
        if result.suite.tasks != prior.tasks + extra:
            raise Rejected(
                "The proposed mechanism did not establish new discriminatory power. "
                "Investigate a different mechanism or proceed with program research."
            )
        return "confirmed_regression"


class Challenge:
    """Bind the independent reference and disposable control to the core calibrator."""

    def __init__(self, context, mutant, addition):
        self.context = context
        self.mutant = mutant
        self.addition = addition

    def challenge(self, goal, incumbent, development):
        return "disposable"

    def evaluate(self, version, cases):
        ctx = self.context
        if version == "reference":
            source, mode = ctx.binding, "reference"
        else:
            source, mode = self.mutant, "solve"
        specs = [json.loads(c.specification) for c in cases]
        rows = answers(ctx.image, source, mode, [s["input"] for s in specs])
        if any("error" in row for row in rows):
            raise Rejected("A control failed to execute during calibration.")
        return {
            case.task_id: matches(row, s["expected"])
            for case, s, row in zip(cases, specs, rows, strict=True)
        }

    def review(self, goal, incumbent, challenger):
        # Use the development side only. The reviewer never sees source or labels.
        ctx = self.context
        rows = measure(ctx.image, self.mutant, self.addition.development)
        for index, row in enumerate(rows.values()):
            if row["passed"] or "error" in row:
                return None
            choices = sorted([row["answer"], row["expected"]], key=canonical_json)
            review = ctx.request(
                f"regression-{index}",
                REGRESSION,
                {"input": row["input"], "A": choices[0], "B": choices[1]},
                ("winner", "reason"),
            )
            correct = (
                "A"
                if canonical_json(choices[0]) == canonical_json(row["expected"])
                else "B"
            )
            if review["winner"].strip() != correct:
                return None
        return "The control lost the independently reviewed behavior."

    def design(self, goal, development, gap):
        return self.addition.tasks
