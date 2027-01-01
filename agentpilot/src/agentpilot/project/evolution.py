"""Run optional evaluation research between ordinary, unmodified Memory batches."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from agentpilot.app.runtime_config import load_app_config
from agentpilot.domain.common import canonical_json, require_text
from agentpilot.evaluation.open_ended import Suite
from agentpilot.policy.memory.summarizer import MemorySummaryExhausted

from .alternatives import Alternative, alternatives, reassess
from .calibration import Calibration, Rejected
from .checks import matches, measure
from .confirmation import confirm
from .coverage import explore, unscored_inputs
from .environment import load_snapshot, run_batch
from .models import DispatchError, provider, save
from .prepare import digest, prepare
from .proposals import (
    InvalidExtension,
    investigate,
    propose,
    reconcile,
    search_differences,
)
from .repository import Repository
from .sandbox import ExecutionFailure

MODES = ("auto", "fixed", "tasks", "evaluator", "both")


def resolve_mode(mode, snapshot):
    if mode not in MODES:
        raise ValueError("unknown evaluation mode")
    if mode == "auto":
        return "both" if snapshot.get("evaluation_origin") == "generated" else "fixed"
    return mode


@dataclass
class Project:
    root: Path
    model: str
    snapshot: dict
    suite: Suite
    binding: str
    source: str

    @classmethod
    def read(cls, path):
        config = load_app_config(path)
        if (
            config.environment.factory
            != "agentpilot.project.environment:create_dependencies"
        ):
            raise ValueError("project evolve requires a prepared Python JSON project")
        repo, snapshot, suite = load_snapshot(config)
        root = config.source_directory
        return cls(
            root,
            config.environment.settings["model"],
            snapshot,
            suite,
            (root / "evaluation/adapter.py").read_text(),
            repo.read(snapshot["revision"]),
        )

    @property
    def config(self):
        return load_app_config(self.root / "runtime.toml")

    @property
    def run_id(self):
        return "project-" + self.config.environment.settings["snapshot"][:12]

    def fork(
        self, folder, source, binding, suite, *, screen_feedback=None, coverage=(), repaired=False,
    ):
        # New private Git seed, SQLite store, policy scope and frozen plan.
        folder.mkdir()
        program = folder / "initial.py"
        program.write_bytes(source.encode())
        adapter = folder / "adapter.py"
        adapter.write_bytes(binding.encode())
        payload = prepare(
            goal=self.suite.goal,
            program=program,
            adapter=adapter,
            output=folder / "project",
            model=self.model,
            _parent_snapshot=self.snapshot,
            _screen_feedback=screen_feedback,
            _coverage=coverage,
            _repaired=repaired,
        )
        next_project = Project.read(payload["config"])
        if (
            next_project.suite != suite
            or next_project.source != source
            or any(
                next_project.snapshot[k] != self.snapshot[k]
                for k in ("image", "contract", "controls")
            )
        ):
            raise ValueError("evaluation changed when freezing the new version")
        return next_project


def _score(image, suite, source, *, exclude=()):
    def count(cases):
        return sum(
            row["passed"]
            for key, row in measure(image, source, cases).items()
            if key not in exclude
        )

    return {
        "development": count(suite.development),
        "comparison": count(suite.validation),
    }


def _select(archive, scores, incumbent):
    # Only admitted artifacts compete. Retain the incumbent on exact ties.
    return max(
        archive,
        key=lambda key: (
            scores[key]["comparison"],
            scores[key]["development"],
            key == incumbent,
        ),
    )


@dataclass
class Selection:
    """Pick a working seed. Only the terminal comparison can publish a change."""

    fixed: bool = False
    trust: str = "hold"
    disputed: tuple[str, ...] = ()
    pending: Alternative | None = None
    last_batch: bool = False
    corrected: tuple[str, ...] = ()
    counterexamples: dict[str, set[str]] = field(default_factory=dict)

    def update(self, decision, prior, revision, compared=None):
        # Invalid decisions cannot lift a hold. A verified replacement resolves
        # a localized dispute only where it actually changed the public answer.
        # A rejected extension with an explicit use decision cannot revoke
        # existing trust or lift an earlier hold. The suite did not change.
        if decision.get("preserve_trust"):
            return
        self.trust = decision.get("trust", "hold")
        self.disputed = decision.get("disputed", ())
        changed = ()
        if revision and revision.evaluator_changed:
            changed = tuple(
                a.task_id for a, b in zip(prior.development, revision.suite.development)
                if a.task_id == b.task_id and a != b
            )
            self.disputed = tuple(k for k in self.disputed if k not in changed)
            if not self.disputed:
                self.trust = "use"
        # A later trust decision can resume exploration. Only a verified
        # correction or a reproduced withdrawal resolves a specific objection.
        if decision.get("status") == "rejected":
            for key, answer in decision.get("counterexamples", {}).items():
                self.counterexamples.setdefault(key, set()).add(answer)
        for key in (*changed, *decision.get("prior_disputed", ())):
            self.counterexamples.pop(key, None)
        # Drop old nominations on a revision. The proposer can make a new
        # one in the same review that proves a public grade was wrong.
        trusted = self.trust == "use" and not self.disputed
        if trusted and not revision and compared is None:
            return
        self.pending = None
        self.corrected = ()
        if (
            not trusted or compared is None
            or decision.get("compared_program") != digest(compared.source)
        ):
            return
        if not revision:
            self.pending = compared
        elif (
            changed and compared.valid_rejection
            and revision.evidence == "confirmed_reference_error"
        ):
            self.corrected = tuple(
                key for key in changed if key not in compared.development_passes
            )
            if self.corrected:
                self.pending = compared

    def check_counterexamples(self, image, suite, initial, challenger):
        """Do not publish a change from a corroborated answer to its disputed target."""
        cases = [c for c in suite.development if c.task_id in self.counterexamples]
        if not cases:
            return None
        try:
            before = measure(image, initial, cases)
            after = measure(image, challenger, cases)
        except ExecutionFailure:
            return {"outcome": "held", "reason": "unreliable_execution"}
        conflicts = [
            key for key, row in before.items()
            if "answer" in row and digest(canonical_json(row["answer"])) in self.counterexamples[key]
            and not row["passed"] and after[key]["passed"]
        ]
        if conflicts:
            return {"outcome": "held", "reason": "unresolved_counterexample", "cases": conflicts}
        return None

    def pending_scores(self, image, suite, initial, scores):
        """Screen one public nomination without admitting it or awarding credit."""
        candidate = self.pending
        if (
            self.fixed
            or self.trust != "use"
            or self.disputed
            or not candidate
            or not (candidate.retestable or (candidate.valid_rejection and self.corrected))
            or digest(candidate.source) in scores
        ):
            return None
        # A gain against a previous parent need not be a gain over the seed.
        # Check individual cases on both splits before spending the one test.
        result = {}
        for split, cases in (("development", suite.development), ("comparison", suite.validation)):
            try:
                before = measure(image, initial, cases)
                after = measure(image, candidate.source, cases)
            except ExecutionFailure:
                return None
            if any(
                "error" in row or (before[k]["passed"] and not row["passed"])
                for k, row in after.items()
            ):
                return None
            gains = {k for k, row in after.items() if row["passed"] and not before[k]["passed"]}
            if split == "development" and self.corrected and gains.isdisjoint(self.corrected):
                return None
            if split == "comparison" and not gains:
                return None
            result[split] = sum(row["passed"] for row in after.values())
        return result

    def nominate_last(self, project, record, initial, scores):
        """The last worker edit has no subsequent public comparison round."""
        if (
            self.fixed or self.trust != "use" or self.disputed or self.corrected
            or record["status"] != "policy_updated"
            or not record.get("actions")
        ):
            return
        baseline = scores[initial]["development"]
        if self.pending and len(self.pending.development_passes) > baseline:
            return
        # Follow the proposer's action order. Never shop for a nomination using
        # private gains. A failed screen ends selection for the entire run.
        for edit in alternatives(project, record, initial).values():
            if len(edit.development_passes) > baseline:
                # Commit to the public gain before inspecting eligibility.
                # An older tie cannot become a fallback after a failed screen.
                self.last_batch = True
                self.pending = edit if edit.retestable else None
                return

    def challenger(self, initial, best, scores, decisions):
        """One nomination before confirmation. A tied edit earns no policy credit."""
        if self.fixed or best != initial or self.trust != "use" or self.last_batch:
            return best
        for decision in reversed(decisions):
            key = decision.get("compared_program")
            if (
                key
                and key != initial
                and decision.get("trust") == "use"
                and scores.get(key) == scores[initial]
            ):
                return key
        return best

    def select(self, archive, scores, incumbent, image, suite, record):
        ranked = _select(archive, scores, incumbent)
        if self.fixed:
            return ranked
        record["trust"] = self.trust
        if self.disputed:
            record["disputed"] = self.disputed
        if ranked == incumbent:
            return incumbent
        decision = {"ranked": ranked, "outcome": "held"}
        record["selection"] = decision
        if self.trust == "hold" and not self.disputed:
            decision["reason"] = "The current ranking has not been cleared for use."
            return incumbent

        if self.disputed:
            # A gain must survive removing both halves of every disputed pair.
            check = {
                k: _score(image, suite, archive[k], exclude=self.disputed)
                for k in (incumbent, ranked)
            }
            if _select(check, check, incumbent) != ranked:
                decision["reason"] = "No independent gain outside the disputed cases."
                return incumbent
        decision["outcome"] = "provisional"
        return ranked


def _counterexamples(development, experiment, disputed):
    """Keep the answer only if a public check refutes the target and blind code agrees."""
    simulations = experiment.get("development_simulation", {})
    violations = experiment.get("violations", {})
    return {
        key: digest(canonical_json(row["answer"]))
        for key in disputed
        if (row := development.get(key)) and "answer" in row and not row["passed"]
        and matches(simulations.get(key, {}), row["answer"])
        and set(violations.get(key, {})) == {"grader"}
    }


def _review(
    project, source, client, model, mode, folder, history, can_finish, exposed, choices,
    coverage=(),
):
    snap = project.snapshot
    dev = measure(snap["image"], source, project.suite.development)
    decision = {"before": project.suite.suite_id}
    context = Calibration(
        client,
        model,
        folder,
        snap["image"],
        snap["contract"],
        project.suite,
        snap["controls"],
        project.binding,
        source,
        mode,
        exposed,
        coverage,
        repaired=snap.get("repaired_evaluator", False),
    )
    try:
        experiment = investigate(
            client, model, folder, project, source, dev, history, choices
        )
        compared = experiment.get("compared")
        alternative = choices[compared].source if compared else None
        if compared:
            decision["compared"] = compared
            decision["compared_program"] = digest(alternative)
            search_differences(
                client, model, folder, project, source, alternative, experiment, exposed
            )
            decision["search_differences"] = len(experiment.get("search", ()))
        context.test_shortcut(experiment, dev)
        if "shortcut" in experiment:
            decision["shortcut"] = experiment["shortcut"]
        context.simulate(experiment, explore=True, development=dev)
        if coverage:
            decision["coverage_trials"] = len(experiment.get("coverage_trials", ()))
        challenge_edit = (
            compared and mode == "both" and snap.get("evaluation_origin") == "generated"
        )
        if context.simulation and (challenge_edit or (not compared and experiment.get("simulate"))):
            prior = len(experiment.get("search", ()))
            search_differences(
                client, model, folder, project, source, context.simulation,
                experiment, exposed, simulation=True, nominee=alternative,
            )
            decision["search_differences"] = len(experiment.get("search", ()))
            if challenge_edit:
                decision["candidate_differences"] = decision["search_differences"] - prior
        reconcile(
            client,
            model,
            folder,
            project,
            source,
            dev,
            experiment,
            alternative,
        )
        if experiment.get("follow_up"):
            context.simulate(experiment)
        trials = experiment.get("trials", {})
        exposed.update(
            canonical_json(row["prediction"]["input"]) for row in trials.values()
        )
        decision["trials"] = len(trials)
        if "hypothesis" in experiment:
            decision["hypothesis"] = experiment["hypothesis"]
        if experiment:
            decision["follow_up"] = len(experiment.get("follow_up", []))
            save(folder / "observations.json", experiment)
        proposal = propose(
            client,
            model,
            folder,
            mode=mode,
            goal=project.suite.goal,
            # A generated description can repeat the precise grading error
            # under investigation. The public rows already show the interface.
            contract=None if snap.get("evaluation_origin") == "generated" else snap["contract"],
            source=source,
            development=dev,
            history=history,
            experiment=experiment,
        )
        exposed.update(canonical_json(p["input"]) for p in proposal.probes)
        decision.update(
            action=proposal.action,
            trust=proposal.trust,
            disputed=proposal.disputed,
            reason=proposal.reason,
            requirement=proposal.requirement,
        )
        if proposal.action == "continue_program_rsi":
            if proposal.focus and snap.get("evaluation_origin") == "generated":
                examples = unscored_inputs(proposal.focus, project.suite, snap["controls"])
                if examples:
                    decision["focus"] = {"unscored_inputs": examples}
            return decision | {"status": "continue"}, None
        if proposal.action == "finish":
            if proposal.trust != "use":
                raise Rejected("Resolve the disputed grading before finishing.")
            if can_finish and all(row["passed"] for row in dev.values()):
                return decision | {"status": "finish"}, None
            raise Rejected(
                "Completion has not been established. Investigate the remaining gaps."
            )
        revision = context.verify(proposal)
        if snap.get("evaluation_origin") == "generated":
            prior = {c.task_id: c.specification for c in project.suite.development}
            changed = [
                c.task_id for c in revision.suite.development
                if c.specification != prior.get(c.task_id)
            ]
            if changed:
                decision["focus"] = {"revised_development": changed}
        added = revision.suite.tasks[len(project.suite.tasks) :]
        decision.update(
            status="accepted",
            after=revision.suite.suite_id,
            added=len(added),
            corrected=revision.changed_answers,
            evaluator_changed=revision.evaluator_changed,
            evidence=revision.evidence,
            shared_errors=revision.shared_errors,
        )
        return decision, revision
    except DispatchError:
        raise
    except Rejected as exc:
        if context.unresolved:
            decision["unresolved"] = context.unresolved
        if context.withdrawal:
            if decision.get("disputed"):
                decision.update(prior_disputed=decision["disputed"], disputed=())
            decision.update(trust="use", prior_trust="hold", withdrawal=context.withdrawal)
        feedback = str(exc)
        if (
            snap.get("evaluation_origin") == "generated"
            and decision.get("action") == "repair_evaluator"
            and (evidence := _counterexamples(dev, experiment, decision["disputed"]))
        ):
            decision["counterexamples"] = evidence
            feedback += (
                f" A public check and independent simulation challenge {', '.join(evidence)}. "
                "Recheck the original rule. To resolve a disputed target, request a repair "
                "with its ID and a local hold. A bare trust decision cannot settle it."
            )
        return decision | {"status": "rejected", "feedback": feedback}, None
    except (ValueError, SyntaxError, TypeError) as exc:
        if isinstance(exc, InvalidExtension):
            decision["preserve_trust"] = True
        # Private examples and control details must never enter the next prompt.
        save(folder / "failure.json", {"type": type(exc).__name__, "error": str(exc)})
        return decision | {
            "status": "rejected",
            "feedback": "Invalid draft or failed verification.",
        }, None


def _execute(project, batch_id, rounds, archive, scores, *, focus=None):
    result = run_batch(
        project.config, run_id=project.run_id, batch_id=batch_id, rounds=rounds,
        **({"focus": focus} if focus else {}),
    )
    record = {
        "batch": batch_id,
        "status": result.batch.status.value,
        "run_id": project.run_id,
        "suite": project.suite.suite_id,
        "pairs": len(project.suite.tasks),
        "actions": [],
    }
    public = []
    for obs in result.observations:
        action = {
            "id": obs.action_id,
            "tier": obs.evidence_tier.value,
            "effectiveness": obs.effectiveness.label.value,
        }
        record["actions"].append(action)
        if obs.evaluation_validity.value != "valid" or action["tier"] != "adaptive_b":
            continue
        folder = project.root / "execution" / obs.action_id
        data = json.loads((folder / "measurements.json").read_text())
        child = data["child"]
        if (
            data["suite_id"] != record["suite"]
            or data["outcome"]["action_id"] != obs.action_id
        ):
            raise ValueError("inconsistent measurement provenance")

        source = Repository(project.root / "program").read(child)
        key = digest(source)
        fate = data["outcome"]["admission_fate"]
        action.update(commit=child, program=key, admission=fate)
        feedback = data["outcome"].get("estimator_identity", {}).get("feedback")
        if feedback:
            action["feedback"] = feedback
        public.append(
            {
                "development_passes": [
                    key for key, row in data["development"].items() if row["passed"]
                ],
                "development_failures": [
                    {
                        "dimension": row["dimension"],
                        "input": row["input"],
                        "answer": row.get("answer"),
                        "error": row.get("error"),
                        "expected": row["expected"],
                    }
                    for row in data["development"].values()
                    if not row["passed"]
                ],
            }
        )
        if fate == "admitted":
            archive[key] = source
            scores[key] = {
                "development": sum(v["passed"] for v in data["development"].values()),
                "comparison": sum(
                    v["passed"] for v in data["comparison"][child].values()
                ),
            }
    return record, public


def _rescore_revision(project, revision, archive, best, candidate):
    """Stage every measurement before publishing a revision or admitting an edit."""
    image = project.snapshot["image"]
    staged = dict(archive)
    version = {}
    if candidate and digest(candidate.source) not in staged:
        result = reassess(image, project.suite, revision.suite, staged[best], candidate)
        if result:
            version["reassessment"] = result
            if result["admitted"]:
                staged[result["program"]] = candidate.source
    version["scores"] = {
        key: _score(image, revision.suite, code) for key, code in staged.items()
    }
    return version, staged


def evolve(
    *, config, output, batches, rounds=1, reviews=2, mode="auto", outer_model=None,
    confirmation_model=None, on_progress=None,
):
    if any(type(n) is not int or n < 1 for n in (batches, rounds, reviews)):
        raise ValueError("batches, rounds and reviews must be positive integers")
    seed = Project.read(config)
    mode = resolve_mode(mode, seed.snapshot)
    model = (
        seed.model if outer_model is None else require_text(outer_model, "outer_model")
    )
    # Choose before any observations. A failed confirmation cannot switch models.
    final_model = (
        model if confirmation_model is None else require_text(confirmation_model, "confirmation_model")
    )
    root = output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    client = provider(model) if mode != "fixed" else None
    image = seed.snapshot["image"]
    coverage = ()
    if mode in ("both", "evaluator") and seed.snapshot.get("evaluation_origin") == "generated":
        coverage = explore(client, model, root / "coverage", seed)
    project = seed.fork(
        root / "v0",
        seed.source,
        seed.binding,
        seed.suite,
        screen_feedback=mode != "fixed",
        coverage=coverage,
    )
    best = digest(project.source)
    archive = {best: project.source}
    scores = {best: _score(image, project.suite, project.source)}
    report = {
        "mode": mode,
        "outer_model": model if mode != "fixed" else None,
        "confirmation_model": final_model if mode != "fixed" else None,
        "program_model": seed.model,
        "initial": best,
        "initial_suite": project.suite.suite_id,
        "initial_scores": scores[best],
        "decisions": [],
        "batches": [],
        "versions": [],
    }
    history = []
    exposed = {canonical_json(x) for x in seed.snapshot.get("unscored_inputs", ())}
    exposed.update(canonical_json(x) for _, x in coverage)
    if coverage:
        report["coverage_inputs"] = len(coverage)
    choices = {}
    selection = Selection(fixed=mode == "fixed")

    def checkpoint(status):
        if on_progress is not None:
            on_progress(len(report["batches"]))
        published = best if selection.fixed else report["initial"]
        # Only a completed earlier batch can supply a challenger when the
        # final batch never planned an action or failed to update memory.
        terminal = not selection.fixed and status in (
            "finished", "budget_exhausted", "planning_exhausted", "summary_exhausted"
        )
        challenger = best
        finalists = archive
        final_scores = dict(scores)
        if terminal:
            challenger = selection.challenger(
                published, best, scores, report["decisions"]
            )
            if challenger != best:
                report["nomination"] = "proposer_comparison_on_tie"
            elif challenger == published and selection.pending:
                measured = selection.pending_scores(image, project.suite, seed.source, scores)
                if measured:
                    edit = selection.pending
                    challenger = digest(edit.source)
                    finalists = {**archive, challenger: edit.source}
                    final_scores[challenger] = measured
                    if selection.corrected:
                        report["nomination"] = "proposer_comparison_after_correction"
                    elif selection.last_batch:
                        report["nomination"] = "final_batch_inconclusive_gain"
                    else:
                        report["nomination"] = "proposer_comparison_on_inconclusive_gain"
                    report["nominated_action"] = edit.action_id
        if not selection.fixed:
            report["candidate"] = challenger
            (root / "candidate.py").write_bytes(finalists[challenger].encode())
        if terminal:
            if challenger == published:
                outcome = {"outcome": "unchanged", "reason": "no_challenger"}
            elif selection.trust == "hold" and not selection.disputed:
                outcome = {"outcome": "held", "reason": "unresolved_evaluator"}
            else:
                outcome = selection.check_counterexamples(
                    image, project.suite, seed.source, finalists[challenger]
                ) or confirm(
                    client if final_model == model else provider(final_model),
                    final_model,
                    root / "confirmation",
                    project,
                    seed.source,
                    finalists[challenger],
                    exposed,
                )
            report["confirmation"] = outcome
            if outcome["outcome"] == "confirmed":
                published = challenger
        report.update(
            status=status,
            selected=published,
            scores=final_scores,
            pairs=len(project.suite.tasks),
            suite=project.suite.suite_id,
            config=str(project.root / "runtime.toml"),
            program=str(root / "best.py"),
        )
        (root / "best.py").write_bytes(finalists[published].encode())
        save(root / "evolution.json", report)

    checkpoint("running")
    for index in range(1, batches + 1):
        batch_id = f"batch-{index}"
        focus = None
        if mode != "fixed":
            for attempt in range(1, reviews + 1):
                folder = root / f"review-{index}-{attempt}"
                folder.mkdir()
                can_finish = index > 1 and scores[best]["comparison"] == len(
                    project.suite.tasks
                )
                decision, revision = _review(
                    project,
                    archive[best],
                    client,
                    model,
                    mode,
                    folder,
                    history,
                    can_finish,
                    exposed,
                    choices,
                    coverage,
                )
                if (folder / "derivation.json").exists():
                    decision["derivation"] = True
                if revision:
                    try:
                        version, staged = _rescore_revision(
                            project,
                            revision,
                            archive,
                            best,
                            choices.get(decision.get("compared")),
                        )
                    except ExecutionFailure:
                        # A program may time out on newly proposed inputs.
                        # Retain the last complete suite and all its scores.
                        revision = None
                        for key in (
                            "after",
                            "added",
                            "corrected",
                            "evaluator_changed",
                            "evidence",
                            "shared_errors",
                        ):
                            decision.pop(key)
                        decision.pop("focus", None)
                        decision.update(
                            status="rejected",
                            feedback="Could not remeasure all programs on the proposed suite.",
                        )
                selection.update(
                    decision, project.suite, revision, choices.get(decision.get("compared"))
                )
                if decision.get("focus") and decision["status"] in ("continue", "accepted"):
                    focus = {**decision["focus"], "requirement": decision["requirement"]}
                save(folder / "decision.json", decision)
                report["decisions"].append({"review": folder.name, **decision})
                history.append(
                    {
                        k: decision[k]
                        for k in (
                            "action",
                            "trust",
                            "disputed",
                            "evaluator_changed",
                            "hypothesis",
                            "reason",
                            "withdrawal",
                            "status",
                            "feedback",
                            "unresolved",
                        )
                        if k in decision
                    }
                )
                if decision["status"] == "finish":
                    checkpoint("finished")
                    return report
                if revision:
                    archive = staged
                    scores = dict(version["scores"])
                    name = f"v{len(report['versions']) + 1}"
                    version["version"] = name
                    best = selection.select(
                        archive, scores, best, image, revision.suite, version
                    )
                    project = project.fork(
                        root / name,
                        archive[best],
                        revision.binding,
                        revision.suite,
                        screen_feedback=True,
                        coverage=coverage,
                        repaired=revision.evaluator_changed,
                    )
                    version.update(
                        run_id=project.run_id,
                        suite=project.suite.suite_id,
                        selected=best,
                    )
                    report["versions"].append(version)
                checkpoint("running")
                if decision["status"] != "rejected":
                    break
        try:
            record, visible = _execute(
                project, batch_id, rounds, archive, scores,
                **({"focus": focus} if focus else {}),
            )
        except MemorySummaryExhausted:
            if selection.fixed:
                raise
            # The core marked this batch failed after spending its bounded,
            # accounted summary attempts. Never mine its edits or resume it.
            failure = {
                "batch": batch_id,
                "run_id": project.run_id,
                "suite": project.suite.suite_id,
                "status": "summary_exhausted",
                "config": str(project.root / "runtime.toml"),
                "selected": best,
                "actions": [],
            }
            report["batches"].append(failure)
            if index == batches:
                checkpoint("summary_exhausted")
                return report
            choices = {}
            project = project.fork(
                root / f"restart-{index}", archive[best], project.binding, project.suite,
                screen_feedback=True, coverage=coverage,
            )
            failure["restart"] = project.run_id
            checkpoint("running")
            continue
        best = selection.select(archive, scores, best, image, project.suite, record)
        record.update(selected=best, scores=dict(scores))
        report["batches"].append(record)
        if mode != "fixed" and index < batches:
            choices = alternatives(project, record, best)
        elif index == batches and best == report["initial"]:
            selection.nominate_last(project, record, best, scores)
        progress = {"batch": batch_id, "attempts": visible}
        # Only surface the public rationale, never internal ranking data.
        if "selection" in record and record["selection"]["outcome"] == "held":
            progress["selection_concern"] = record["selection"]["reason"]
        history.append(progress)
        checkpoint("running")
        if record["status"] != "policy_updated":
            checkpoint(record["status"])
            return report
    checkpoint("budget_exhausted")
    return report
