"""Guard exploratory feedback and terminal publication without a model or Docker."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agentpilot.domain import (
    EvaluationValidity,
    EvidenceTier,
    ImplementationAdherence,
    OutcomeAttribution,
    PairedOutcome,
    WorkerExecutionStatus,
    canonical_json,
    utc_now,
)
from agentpilot.evaluation import EffectivenessRule, classify_effectiveness
from agentpilot.project import author, checks, confirmation, environment
from agentpilot.project.models import DispatchError
from agentpilot.project.prepare import digest
from agentpilot.project.reliability import screen_feedback, sign_probability
from agentpilot.project.sandbox import ExecutionFailure
from test_project_adapter import (
    ADAPTER,
    COMPATIBLE,
    CONTRACT,
    GOAL,
    PROGRAM,
    receipt,
    run_fixture,
)

GOOD = "def solve(data): return len(set(data))"
REFERENCE = "def reference(data): return len(set(data))"


class IsolationTests(unittest.TestCase):
    def test_non_project_factory_never_enters_the_project_batch(self):
        config = SimpleNamespace(environment=SimpleNamespace(factory="other:factory"))
        with patch.object(environment, "create_dependencies") as create:
            with self.assertRaisesRegex(ValueError, "prepared Python"):
                environment.run_batch(config, run_id="r", batch_id="b", rounds=1)
            create.assert_not_called()

    def test_host_and_core_do_not_import_project_or_arena_on_startup(self):
        import subprocess
        import sys

        code = """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('agentpilot_arena', 'rsi_arena') or name == 'agentpilot.project':
            raise ImportError(name)
sys.meta_path.insert(0, Block())
from agentpilot.app.cli import main
assert main(['doctor']) == 0
assert 'agentpilot.project' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)


class FeedbackTests(unittest.TestCase):
    def feedback(self, deltas, *, dimension=str, constraints=True):
        mean = sum(deltas) / len(deltas)
        lower = mean - 0.2
        outcome = PairedOutcome(
            outcome_id="outcome",
            action_id="action",
            evidence_tier=EvidenceTier.ADAPTIVE_B,
            evaluation_plan_record_id="plan",
            validity=EvaluationValidity.VALID,
            attribution=OutcomeAttribution.ATTRIBUTABLE,
            signed_effectiveness_statistic=lower,
            constraints_pass=constraints,
            completed_at=utc_now(),
            primary_delta_mean=mean,
            primary_delta_lower=lower,
            admission_fate="admitted" if lower >= 0 and constraints else "rejected",
        )
        parent = {
            i: {"dimension": dimension(i), "passed": d < 0}
            for i, d in enumerate(deltas)
        }
        child = {i: {"passed": d > 0} for i, d in enumerate(deltas)}
        result = screen_feedback(outcome, parent, child)
        self.assertEqual(outcome.primary_delta_lower, result.primary_delta_lower)
        self.assertEqual(outcome.primary_delta_mean, result.primary_delta_mean)
        self.assertEqual(outcome.admission_fate, result.admission_fate)
        worker = SimpleNamespace(
            action_id="action",
            status=WorkerExecutionStatus.COMPLETED,
            adherence=ImplementationAdherence.FOLLOWED,
        )
        observation = classify_effectiveness(
            worker, result, EffectivenessRule(0, "lower_bound")
        )
        return observation.label.value, result

    def test_exploration_and_directional_learning_are_separate(self):
        for changes in ([0] * 8, [1] + [0] * 6, [1] * 5, [-1] * 5, [1, -1] * 10):
            with self.subTest(changes=changes):
                label, result = self.feedback(changes)
                self.assertEqual(label, "skip")
                self.assertIsNone(result.signed_effectiveness_statistic)
                self.assertFalse(result.estimator_identity["feedback"]["resolved"])
        self.assertEqual(self.feedback([1] * 6)[0], "success")
        self.assertEqual(self.feedback([-1] * 6)[0], "failure")
        self.assertEqual(self.feedback([1] * 6, constraints=False)[0], "failure")

    def test_family_repetition_and_disagreement_cannot_multiply_evidence(self):
        label, result = self.feedback(
            [1] * 20, dimension=lambda i: " One  RULE" if i % 2 else "one rule "
        )
        self.assertEqual(label, "skip")
        self.assertEqual(result.estimator_identity["feedback"]["families"], 1)
        label, _ = self.feedback(
            [1] * 12 + [-1] * 20, dimension=lambda i: str(min(i, 12))
        )
        self.assertEqual(label, "skip")

    def test_exact_tails(self):
        self.assertEqual(sign_probability(0, 0), 1)
        self.assertEqual(sign_probability(5, 0), 1 / 32)
        self.assertEqual(sign_probability(5, 0, two_sided=True), 1 / 16)
        self.assertEqual(sign_probability(0, 5, two_sided=True), 1 / 16)
        self.assertEqual(sign_probability(7, 1), 9 / 256)
        self.assertEqual(sign_probability(5, 5, two_sided=True), 1)


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(checks, "invoke", run_fixture))
        contract, suite, controls = checks.design("image", GOAL, ADAPTER)
        self.project = SimpleNamespace(
            snapshot={"image": "image", "contract": contract, "controls": controls},
            binding=ADAPTER,
            suite=suite,
        )
        self.client = Mock()

    def compare(
        self,
        a,
        b,
        *,
        initial=PROGRAM,
        candidate=GOOD,
        oracle=REFERENCE,
        reconstruction=None,
        assessment=None,
        blind_prediction=None,
        calculation="Repeated words only contribute once.",
        invariant="",
        citation="unique words",
        reconsideration=None,
        revision="",
        exposed=(),
        supplement="",
        refinement="",
    ):
        stress = {"source": "def generate(seed): return " + b}
        if self.project.snapshot.get("evaluation_origin") == "generated":
            stress["failure_mode"] = "Repeated values change the count."
        primary = iter(
            [
                receipt(COMPATIBLE),
                receipt({"source": "def generate(seed): return " + a}),
                receipt(stress),
                receipt({"source": oracle}),
                *(reconstruction if isinstance(reconstruction, tuple)
                  else (receipt({"source": reconstruction or oracle}),)),
            ]
        )

        def complete(request):
            data = json.loads(request.prompt)
            if confirmation.REFINE_CONTRAST in request.system:
                if isinstance(refinement, Exception):
                    raise refinement
                if isinstance(refinement, tuple):
                    return receipt({"source": next(refinements)})
                return receipt({"source": refinement})
            if "public_differences" in data:
                if not isinstance(supplement, str):
                    return supplement
                return receipt({"source": supplement})
            if "requirement" in data and "unlabeled_inputs" in data:
                if "check" in data:
                    if isinstance(revision, Exception):
                        raise revision
                    return receipt({"source": revision})
                return receipt({"source": reconsideration})
            if set(data) == {"goal", "input"}:
                return receipt({
                    "calculation": calculation,
                    "verified_output": (
                        blind_prediction if blind_prediction is not None
                        else assessment.get("verified_output", "1")
                    ),
                })
            if "cases" in data:
                if "invariant" in request.response_schema["properties"]:
                    return receipt({
                        "requirement": citation,
                        "finding": "Count the distinct input words.",
                        "invariant": invariant,
                    })
                if isinstance(assessment, Exception):
                    raise assessment
                response = {
                    "witness": '["z","z"]',
                    "requirement": "unique words",
                    "finding": "The repeated word contributes exactly once.",
                    "verified_output": "1",
                    **assessment,
                }
                return receipt({k: response[k] for k in request.response_schema["properties"]})
            return next(primary)

        refinements = iter(refinement) if isinstance(refinement, tuple) else None
        self.client.complete.side_effect = complete
        return confirmation.confirm(
            self.client,
            "model",
            self.root / "confirmation",
            self.project,
            initial,
            candidate,
            set(exposed),
        )

    def test_comparison_repeats_are_stability_checks_only_in_open_projects(self):
        runner = SimpleNamespace(
            suite=self.project.suite, snapshot=self.project.snapshot
        )
        unstable = "seen = 0\ndef solve(data):\n    global seen\n    seen += 1\n    return seen"
        with patch.object(environment, "measure", wraps=checks.measure) as measure:
            environment.Runner._comparison(runner, unstable)
            self.assertEqual(measure.call_count, 1)
            runner.snapshot["screen_feedback"] = True
            stable = environment.Runner._comparison(runner, GOOD)
            self.assertEqual(len(stable), len(self.project.suite.validation))
            self.assertEqual(measure.call_count, 3)
            with self.assertRaisesRegex(ExecutionFailure, "unstable"):
                environment.Runner._comparison(runner, unstable)

    def test_only_proven_input_violations_can_be_excluded(self):
        spec = {
            **COMPATIBLE,
            "input_check": (
                "def violation(data):\n"
                "    if not data: raise ValueError('unknown')\n"
                "    return 'a list' if data == ['exclude'] else 'invented assumption'"
            ),
        }
        issues = list(
            author.input_issues("image", spec, GOAL, [["exclude"], ["ok"]], strict=True)
        )
        self.assertIn("a list", issues[0])
        self.assertIsNone(issues[1])
        with self.assertRaisesRegex(ValueError, "could not evaluate"):
            list(author.input_issues("image", spec, GOAL, [[]], strict=True))

    def test_uncited_objections_cannot_supply_terminal_gains_or_trigger_redraws(self):
        check = "def violation(data): return 'too long' if len(data) > 2 else None"
        with patch.dict(COMPATIBLE, input_check=check):
            result = self.compare(
                "['ordinary'+str(seed)] * 2",
                "['stress'+str(seed)] * (2 if seed < 16 else 3)",
            )
        self.assertEqual(result["invalid_inputs"], {"ordinary": 0, "stress": confirmation.DRAWS})
        self.assertEqual(result["sizes"], {"ordinary": confirmation.DRAWS, "stress": 0})
        self.assertEqual(result["reason"], "insufficient_fresh_cases")
        self.assertEqual(self.client.complete.call_count, 3)

    def test_only_fresh_deduplicated_inputs_can_supply_independent_support(self):
        result = self.compare(
            "['one','one']",
            "['pilot' if seed < 16 else 'q'] * 2",
        )
        self.assertEqual(result["reason"], "insufficient_fresh_cases")
        self.assertEqual(result["sizes"], {"ordinary": 0, "stress": 1})
        self.assertEqual(result["pilot_differences"], {"ordinary": 0, "stress": 1})
        self.assertEqual(self.client.complete.call_count, 5)

    def test_one_fresh_pilot_difference_can_request_blind_coverage_but_never_count(self):
        result = self.compare(
            "['rare'] * 2 if seed < 16 else ['normal'+str(seed)]",
            "['stress'+str(seed)] * 2",
            supplement="def generate(seed): return ['extra'+str(seed)] * 3",
        )
        self.assertEqual(result["pilot_differences"], {"ordinary": 1, "stress": 16})
        self.assertEqual(result["supplemented"], ["ordinary"])
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["support"], 1 + confirmation.DRAWS)
        self.assertEqual(result["public_support"], 1)
        requests = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertNotIn("rare", str(requests))
        self.assertEqual(requests[2]["public_differences"], [["one", "one"]])

    def test_supplement_keeps_original_workload_and_its_regression_veto(self):
        result = self.compare(
            "['rare'] * 2 if seed < 16 else ['exception']",
            "['stress'+str(seed)] * 2",
            supplement="def generate(seed): return ['extra'+str(seed)] * 3",
            candidate="def solve(data): return 0 if data == ['exception'] else len(set(data))",
        )
        self.assertEqual(result["supplemented"], ["ordinary"])
        self.assertEqual(result["reason"], "observed_regression")
        self.assertEqual(result["regressions"], 1)

    def test_control_comparison_and_trial_reuse_is_excluded(self):
        for i, value in enumerate((["x", "x"], ["private"], ["trial", "trial"])):
            with self.subTest(value=value):
                self.root = self.root / str(i)
                self.root.mkdir()
                result = self.compare(
                    "['pilot'] * 2 if seed < 16 else " + repr(value),
                    "['z'] * 2",
                    exposed=[canonical_json(["trial", "trial"])],
                )
                self.assertEqual(result["sizes"]["ordinary"], 0)
                self.assertEqual(result["outcome"], "held")

    def test_uninformative_pilot_can_only_add_a_blind_workload(self):
        result = self.compare(
            "['u'+str(seed)]",
            "['v'+str(seed)] * 2",
            supplement="def generate(seed): return ['extra'+str(seed)] * 3",
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["supplemented"], ["ordinary"])
        self.assertEqual(
            result["sizes"],
            {"ordinary": confirmation.DRAWS * 2, "stress": confirmation.DRAWS},
        )
        self.assertEqual(result["gains"]["ordinary"], confirmation.DRAWS)
        prompts = [
            json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list
        ]
        (contrast,) = [p for p in prompts if "public_differences" in p]
        self.assertEqual(
            contrast,
            {
                "goal": GOAL,
                "contract": CONTRACT,
                "public_differences": [["one", "one"]],
            },
        )

    def test_tied_programs_can_use_public_trials_but_never_hidden_contrasts(self):
        trial = ["rare", "rare"]
        result = self.compare(
            "['u'+str(seed)]",
            "['v'+str(seed)] * 2",
            initial="def solve(data): return len(set(data)) if 'one' in data else len(data)",
            exposed=map(canonical_json, [trial, ["x", "x"], ["b", "a", "b"]]),
            supplement="def generate(seed): return ['extra'+str(seed)] * 3",
        )
        self.assertEqual(result["outcome"], "confirmed")
        prompts = [json.loads(call.args[0].prompt) for call in self.client.complete.call_args_list]
        self.assertEqual([p["public_differences"] for p in prompts if "public_differences" in p], [[trial]])
        self.assertEqual(set(prompts[-1]), {"goal", "unlabeled_inputs", "input_type", "output_type"})

    def test_refine_a_tied_supplement_only_once_without_extra_draws(self):
        first = "def generate(seed): return ['extra'+str(seed)]"
        corrected = "def vary(data, seed): data.append(str(seed)); return data"
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            supplement=first, refinement=corrected,
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["contrasts"], {"ordinary": ["inconclusive", "distinguished"]})
        self.assertEqual(result["sizes"]["ordinary"], 2 * confirmation.DRAWS)
        self.assertEqual(result["gains"]["ordinary"], confirmation.DRAWS)
        self.assertEqual(result["support"], 1 + confirmation.DRAWS)
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        first_request, repair = [p for p in prompts if "public_differences" in p]
        self.assertEqual(first_request, repair)
        self.assertEqual(repair, {
            "goal": GOAL, "contract": CONTRACT, "public_differences": [["one", "one"]],
        })
        self.assertEqual(len(prompts), 6)

    def test_truncated_supplement_uses_only_the_blind_revision(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            supplement=receipt({}, raw_finish_reason="length"),
            refinement="def vary(data, seed): return data + [str(seed)]",
        )
        self.assertEqual(result["contrasts"], {"ordinary": ["invalid_response", "distinguished"]})
        self.assertEqual(result["support"], 1 + confirmation.DRAWS)
        self.assertEqual(self.client.complete.call_count, 6)
        self.assertEqual(result["outcome"], "confirmed")

    def test_explicitly_declined_supplement_does_not_trigger_revision(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            supplement="", refinement=AssertionError("declined"),
        )
        self.assertEqual(result["contrasts"], {"ordinary": ["declined"]})
        self.assertEqual(result["reason"], "insufficient_support")

    def test_untagged_public_contrast_repetition_cannot_supply_a_significant_gain(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)]",
            supplement="def generate(seed): return [str(seed)] * (2 + seed % 3)",
        )
        self.assertEqual(result["reason"], "insufficient_support")
        self.assertEqual(result["public_support"], 1)
        self.assertEqual(result["support"], 1)
        self.assertEqual(result["p"], 0.5)
        self.assertEqual(result["gains"], dict.fromkeys(("ordinary", "stress"), confirmation.DRAWS))

    def test_variants_of_one_public_input_are_one_win_even_across_workloads(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)]",
            supplement="def generate(seed): return ['one','one']",
            refinement=(
                "def vary(data, seed): return data + ['a'+str(seed)]",
                "def vary(data, seed): return data + ['b'+str(seed)]",
            ),
        )
        self.assertEqual(result["gains"], dict.fromkeys(("ordinary", "stress"), confirmation.DRAWS))
        self.assertEqual(result["support"], 1)
        self.assertEqual(result["p"], 0.5)
        self.assertEqual(result["reason"], "insufficient_support")
        cases = json.loads((self.root / "confirmation/cases.json").read_text())
        self.assertEqual(set(cases["origins"].values()), {digest('["one","one"]')})

    def test_revision_can_use_fresh_experiments_but_preserves_all_regressions(self):
        public = [[str(i), str(i)] for i in range(5)]
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            initial="def solve(data): return len(set(data)) if 'bad' in data else len(data)",
            candidate="def solve(data): return len(data) if 'bad' in data else len(set(data))",
            exposed=map(canonical_json, public + [["x", "x"], ["b", "a", "b"], ["one", "one"]]),
            supplement="def generate(seed): return ['extra'+str(seed)]",
            refinement="def vary(data, seed): return data + [str(seed)] + (['bad'] if seed%2 else [])",
        )
        self.assertEqual(result["reason"], "observed_regression")
        self.assertGreater(result["regressions"], 0)
        first, revised = [
            json.loads(c.args[0].prompt)["public_differences"]
            for c in self.client.complete.call_args_list if "public_differences" in c.args[0].prompt
        ]
        self.assertEqual(first, [["one", "one"]])
        self.assertEqual(revised, first + public)

    def test_refinement_keeps_the_original_when_no_better_sampler_is_found(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            supplement="def generate(seed): return ['extra'+str(seed)]",
            refinement="def vary(data, seed): return ['test'+str(seed)]",
        )
        self.assertEqual(result["contrasts"]["ordinary"], ["inconclusive", "inconclusive"])
        self.assertEqual(result["outcome"], "held")
        ordinary = json.loads((self.root / "confirmation/cases.json").read_text())["groups"]["ordinary"]
        self.assertTrue(any(x[0].startswith("extra") for x in ordinary))
        self.assertFalse(any(x[0].startswith("test") for x in ordinary))

    def test_repeating_public_disagreement_is_not_a_fresh_contrast(self):
        result = self.compare(
            "['u'+str(seed)]", "['v'+str(seed)] * 2",
            supplement="def generate(seed): return ['one','one']",
            refinement="def vary(data, seed): return ['v0','v0'] if seed>=16 else ['new'+str(seed)]*2",
        )
        self.assertEqual(result["contrasts"]["ordinary"], ["inconclusive", "distinguished"])
        self.assertEqual(result["reason"], "insufficient_support")
        self.assertEqual(result["sizes"]["ordinary"], confirmation.DRAWS)

    def test_refinement_never_retries_an_ambiguous_dispatch(self):
        with self.assertRaises(DispatchError):
            self.compare(
                "['u'+str(seed)]", "['v'+str(seed)] * 2",
                supplement="def generate(seed): return ['same']",
                refinement=DispatchError("pending"),
            )
        self.assertEqual(self.client.complete.call_count, 4)
        self.assertFalse((self.root / "confirmation/cases.json").exists())

    def test_oracle_can_repair_a_crash_only_on_excluded_pilots(self):
        broken = "def reference(data): return 1/0 if data and data[0][0]=='p' else len(set(data))"
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return ['pilot' if seed < 16 else str(seed)] * 2"}),
            receipt({"source": ""}),  # One distinct pilot. Decline the supplement.
            receipt({"source": "def generate(seed): return ['v'+str(seed)] * 3"}),
            receipt({"source": broken}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "preflight", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["contrasts"], {"ordinary": ["declined"]})
        repair = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertIn("interface check", repair["preparation_error"])
        self.assertIn(CONTRACT, repair["preparation_error"])
        self.assertEqual(repair["previous_source"], broken)
        self.assertNotIn("pilot", str(repair))
        self.assertNotIn("private", str(repair))
        self.assertEqual(result["fresh"], 2 * confirmation.DRAWS)

    def test_last_oracle_attempt_discards_the_generated_description_after_a_failed_repair(self):
        self.project.snapshot.update(evaluation_origin="generated", contract="stale interpretation")
        broken = "def reference(data): return len(data)"
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"failure_mode": "Repeated values.", "source": "def generate(seed): return ['v'+str(seed)] * 3"}),
            receipt({"source": broken}),
            receipt({"source": broken}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "repair", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(self.client.complete.call_count, 6)
        first, repair, restart = (
            json.loads(call.args[0].prompt) for call in self.client.complete.call_args_list[3:]
        )
        self.assertEqual(set(first), {"goal", "unlabeled_inputs", "input_type", "output_type"})
        self.assertIn("stale interpretation", repair["preparation_error"])
        self.assertEqual(repair["previous_source"], broken)
        self.assertEqual(restart, {**first, "preparation_error": confirmation.RESTART_ORACLE})
        self.assertNotIn("stale interpretation", str(restart))
        self.assertNotIn("private", str(restart))

    def test_conflicting_pilot_types_get_one_goal_only_review_before_sampling(self):
        goal = GOAL + ". Return a number or null if the first word starts with u."
        self.project.suite = replace(self.project.suite, goal=goal)
        reference = "def reference(data): return None if data and data[0].startswith('u') else len(set(data))"
        self.project.binding = reference
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "output_type": "number", "output_quote": "a number"}),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"number": "a number", "null": "or null", "object": "",
                     "boolean": "", "array": "", "string": ""}),
            receipt({"source": "def generate(seed): return ['v'+str(seed)] * 2"}),
            receipt({"source": reference}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "types", self.project, PROGRAM,
            reference.replace("reference", "solve"), set(),
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["output_type_review"], "null or number")
        calls = self.client.complete.call_args_list
        self.assertEqual(len(calls), 5)
        self.assertEqual(json.loads(calls[2].args[0].prompt), {"goal": goal})
        self.assertEqual(json.loads(calls[-1].args[0].prompt)["output_type"], "null or number")

    def test_output_review_cannot_accept_an_uncited_type_or_drop_the_previous_type(self):
        goal = "Return a number or null."
        for i, (number, nothing, allowed) in enumerate((
            ("a number", "or null", True), ("a number", "could be null", False),
            ("", "or null", False), ("", "", False),
        )):
            folder = self.root / str(i)
            folder.mkdir()
            spec = {"output_type": "number", "output_quote": "a number"}
            self.client.complete.return_value = receipt({
                "number": number, "null": nothing, "object": "always an object",
                "boolean": "", "array": "", "string": "",
            })
            author.review_output_options(self.client, "model", folder, goal, spec)
            self.assertEqual(author.type_issue(spec, goal, "output", None) is None, allowed)
            self.assertIsNone(author.type_issue(spec, goal, "output", 0))
            for value in ({}, True, [], ""):
                self.assertIsNotNone(author.type_issue(spec, goal, "output", value))

    def test_no_output_type_reinterpretation_on_formal_draws(self):
        goal = GOAL + ". Return a number."
        self.project.suite = replace(self.project.suite, goal=goal)
        self.project.binding = "def reference(data): return None if len(data[0])>5 else len(set(data))"
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "output_type": "number", "output_quote": "a number"}),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"source": "def generate(seed): return ['v'+str(seed)] * 2"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "frozen", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "held")
        self.assertNotIn("output_type_review", result)
        self.assertEqual(self.client.complete.call_count, 4)

    def test_type_review_does_not_retry_an_unknown_charge(self):
        self.project.suite = replace(self.project.suite, goal=GOAL + ". Return a number.")
        self.project.binding = "def reference(data): return None"
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "output_type": "number", "output_quote": "a number"}),
            receipt({"source": "def generate(seed): return [str(seed)]"}),
            DispatchError("pending"),
        ]
        with self.assertRaises(DispatchError):
            confirmation.confirm(
                self.client, "model", self.root / "billing", self.project, PROGRAM, GOOD, set()
            )
        self.assertEqual(self.client.complete.call_count, 3)
        self.assertFalse((self.root / "billing/cases.json").exists())

    def test_dead_input_checker_can_be_repaired_before_sampling(self):
        self.client.complete.side_effect = [
            receipt({
                **COMPATIBLE, "preconditions": "words",
                "input_check": "def violation(x):\n    if x: return None\n    return",
            }),
            receipt({
                "preconditions": "words",
                "input_check": (
                    "def violation(x): return 'words' if any(type(t)!=str for t in x) else None"
                ),
            }),
        ]
        spec = author.interface_spec(self.client, "model", self.root, GOAL)
        self.assertEqual(json.loads(self.client.complete.call_args.args[0].prompt), {"goal": GOAL})
        good, bad = author.input_issues("image", spec, GOAL, [["one"], [1]], strict=True)
        self.assertIsNone(good)
        self.assertIn("words", bad)

    def test_confirmation_repairs_a_solver_disguised_as_an_input_check(self):
        solver = {"preconditions": "words", "input_check": "def violation(x): return len(x)"}
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "preconditions": "words"}), receipt(solver),
            receipt({"preconditions": "", "input_check": COMPATIBLE["input_check"]}),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"source": "def generate(seed): return ['v'+str(seed)] * 3"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "repair-verdict", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(json.loads(self.client.complete.call_args_list[2].args[0].prompt), {"goal": GOAL})

    def test_repeated_dead_checker_cannot_supply_out_of_domain_gains(self):
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "preconditions": "words"}),
            receipt({"preconditions": "words", "input_check": "def violation(x): return None"}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "broken", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["reason"], "invalid_input_check")
        self.assertEqual(result["outcome"], "held")
        self.assertEqual(self.client.complete.call_count, 2)

    def test_preflight_reports_a_cited_constraint_for_a_broken_sampler(self):
        self.client.complete.side_effect = [
            receipt({**COMPATIBLE, "input_check": (
                "def violation(x): return 'unique words' if x and not isinstance(x[0], str) else None"
            )}),
            receipt({"source": "def generate(seed): return [42] if seed%2 else ['fallback']"}),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"source": "def generate(seed): return ['v'+str(seed)] * 3"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "repair", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["fresh"], 2 * confirmation.DRAWS)
        repair = json.loads(self.client.complete.call_args_list[2].args[0].prompt)
        self.assertIn("unique words", repair["preparation_error"])
        self.assertNotIn("fallback", repair["preparation_error"])
        self.assertNotIn("private", str(repair))

    def test_bad_generated_contract_cannot_anchor_sampler_repairs(self):
        self.project.snapshot.update(evaluation_origin="generated", contract="stale interpretation")
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return 'wrong shape'"}),
            receipt({"source": "def generate(seed): return ['u'+str(seed)] * 2"}),
            receipt({"failure_mode": "Repeated values.", "source": "def generate(seed): return ['v'+str(seed)] * 3"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "repair", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        retry = json.loads(self.client.complete.call_args_list[2].args[0].prompt)
        self.assertIn("unlabeled_inputs", retry)
        self.assertNotIn("contract", retry)
        self.assertNotIn("previous_source", retry)
        self.assertNotIn("private", str(retry))

    def test_repaired_grader_does_not_pass_stale_prose_to_confirmation(self):
        self.project.snapshot.update(
            evaluation_origin="generated", repaired_evaluator=True, contract="stale interpretation"
        )
        result = self.compare("['a'+str(seed)] * 2", "['b'+str(seed)] * 2")
        self.assertEqual(result["outcome"], "confirmed")
        for call in self.client.complete.call_args_list:
            self.assertNotIn("stale interpretation", call.args[0].prompt)

    def test_blocked_execution_checks_every_item_and_rejects_instability(self):
        values = list(range(2 * confirmation.BLOCK + 1))
        with patch.object(confirmation, "answers", wraps=checks.answers) as calls:
            rows = confirmation._stable("image", "def solve(x): return x", "solve", values)
            self.assertEqual([r["answer"] for r in rows], values)
            self.assertEqual(calls.call_count, 6)
            self.assertTrue(all(len(c.args[-1]) <= confirmation.BLOCK for c in calls.call_args_list))
        bad = "i=0\ndef solve(x):\n    global i\n    i+=1\n    return i"
        with self.assertRaisesRegex(ValueError, "unstable_solve"):
            confirmation._stable("image", bad, "solve", values)

    def test_pilot_repeats_do_not_count_and_invalid_generations_consume_draws(self):
        result = self.compare(
            "['unchanged'] * 2", "['pilot'] * 2 if seed < 16 else 1 / 0"
        )
        self.assertEqual(
            result["invalid_inputs"], {"ordinary": 0, "stress": confirmation.DRAWS}
        )
        self.assertEqual(result["sizes"], {"ordinary": 0, "stress": 0})
        self.assertEqual(result["reason"], "insufficient_fresh_cases")
        self.assertEqual(result["outcome"], "held")

    def test_shuffle_requires_matching_seeds_elements_and_both_programs(self):
        left = {0: ["a", "b", "b"], 1: ["c", "d"]}
        right = {1: ["d", "c"], 0: ["b", "b", "a"]}
        programs = (PROGRAM, GOOD)
        self.assertTrue(confirmation._same_pilot("image", programs, left, right))
        ordered = "def solve(data): return data[0]"
        for pair in ((ordered, GOOD), (PROGRAM, ordered)):
            self.assertFalse(confirmation._same_pilot("image", pair, left, right))
        for changed in ({2: right[0], 1: right[1]}, {**right, 0: ["b", "a", "a"]}):
            self.assertFalse(confirmation._same_pilot("image", programs, left, changed))

    def test_a_shuffled_supplement_cannot_replicate_an_ordinary_gain(self):
        result = self.compare(
            "[str(seed), str(seed), 'x']", "['other' + str(seed)]",
            supplement="def generate(seed): return ['x', str(seed), str(seed)]",
        )
        self.assertEqual(result["reason"], "insufficient_support")
        self.assertEqual(result["duplicate_gains"], confirmation.DRAWS)
        self.assertEqual(result["gains"]["stress"], confirmation.DRAWS)
        self.assertEqual(result["support"], confirmation.DRAWS)
        self.assertEqual(result["public_support"], 0)

    def test_a_supplement_can_duplicate_a_later_primary_pilot(self):
        result = self.compare(
            "['ordinary' + str(seed)]", "[str(seed)] * 2",
            supplement="def generate(seed): return [str(seed)] * 2",
        )
        self.assertEqual(result["reason"], "insufficient_support")
        # The first supplement also exhausts all fresh stress pilots, so
        # stress requests its own supplement. Both copies remain vetoes.
        self.assertEqual(result["supplemented"], ["ordinary", "stress"])
        self.assertEqual(result["duplicate_gains"], 2 * confirmation.DRAWS)
        self.assertEqual(result["support"], confirmation.DRAWS)

    def test_a_duplicate_supplement_still_vetoes_regressions(self):
        result = self.compare(
            "[str(seed), str(seed), 'x']", "['other' + str(seed)]",
            supplement=(
                "def generate(seed): return ['x', str(seed), str(seed)] if seed < 16 "
                "else ['bad' + str(seed)]"
            ),
            candidate="def solve(data): return 0 if data and data[0].startswith('bad') else len(set(data))",
        )
        self.assertEqual(result["reason"], "observed_regression")
        self.assertEqual(result["regressions"], confirmation.DRAWS)

    def test_duplicate_primary_pilot_is_repaired_without_disclosing_inputs(self):
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return ['a'+str(seed)] * 2"}),
            receipt({"source": "def generate(seed): return ['a'+str(15-seed)] * 2"}),
            receipt({"source": "def generate(seed): return ['b'+str(seed)] * 3"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "confirmation", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["reference"]["pilots"], 32)
        self.assertEqual(result["support"], 2 * confirmation.DRAWS)
        request = json.loads(self.client.complete.call_args_list[3].args[0].prompt)
        self.assertIn("different failure mechanism", request["preparation_error"])
        self.assertEqual(set(request), {"goal", "contract", "preparation_error", "previous_source"})
        self.assertNotIn("a15", json.dumps(request))

    def test_generated_stress_repairs_its_own_syntax_without_copying_the_first_sampler(self):
        self.project.snapshot.update(evaluation_origin="generated")
        ordinary = "def generate(seed): return ['ordinary'+str(seed)] * 2"
        broken = "def generate(seed): return ['other'+str(seed)] * (3"
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": ordinary}),
            receipt({"failure_mode": "Repeated values.", "source": ordinary}),
            receipt({"failure_mode": "Repeated values.", "source": broken}),
            receipt({"failure_mode": "Repeated values.", "source": broken + ")"}),
            receipt({"source": REFERENCE}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "confirmation", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "confirmed")
        for i in (2, 3, 4):
            request = json.loads(self.client.complete.call_args_list[i].args[0].prompt)
            self.assertNotIn(ordinary, str(request))
            self.assertNotIn("private", str(request))
            if i == 4:
                self.assertEqual(request["previous_source"], broken)
                self.assertIn("never closed", request["preparation_error"])
            else:
                self.assertNotIn("previous_source", request)

    def test_duplicate_primary_workloads_cannot_claim_replication(self):
        duplicate = receipt({"source": "def generate(seed): return [str(seed)] * 2"})
        self.client.complete.side_effect = [receipt(COMPATIBLE), *([duplicate] * 4)]
        result = confirmation.confirm(
            self.client, "model", self.root / "confirmation", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["outcome"], "held")
        self.assertEqual(result["reason"], "invalid_challenges")
        self.assertEqual(self.client.complete.call_count, 5)
        self.assertFalse((self.root / "confirmation/cases.json").exists())

    def test_empty_domain_review_is_not_evidence_of_an_unrestricted_domain(self):
        empty = {**COMPATIBLE, "input_check": ""}
        self.client.complete.side_effect = [
            receipt(empty), receipt({"preconditions": "", "input_check": ""}),
            receipt({"preconditions": "", "input_check": ""}),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "empty", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["reason"], "invalid_input_check")
        self.assertEqual(self.client.complete.call_count, 3)
        self.assertEqual(json.loads(self.client.complete.call_args.args[0].prompt), {"goal": GOAL})
        self.assertFalse((self.root / "empty/cases.json").exists())

    def test_a_small_gain_and_a_gain_on_one_workload_are_unconfirmed(self):
        result = self.compare(
            "['pilot' if seed < 16 else 'a'] * 2",
            "['second' if seed < 16 else 'b'] * 2",
        )
        self.assertEqual(result["p"], 0.25)
        self.assertEqual(result["reason"], "insufficient_support")
        self.root = self.root / "second"
        self.root.mkdir()
        result = self.compare("['n'+str(seed)] * 2", "['x'+str(seed)]")
        self.assertLess(result["p"], 0.05)
        self.assertEqual(result["reason"], "insufficient_support")

    def test_a_regression_blocks_even_a_large_gain(self):
        code = "def solve(data): return 0 if data == ['exception'] else len(set(data))"
        result = self.compare(
            "['n'+str(seed)] * 2",
            "['pilot'] * 2 if seed < 16 else ['exception']",
            candidate=code,
        )
        self.assertLess(result["p"], 0.05)
        self.assertEqual(result["regressions"], 1)
        self.assertEqual(result["reason"], "observed_regression")

    def test_known_controls_can_veto_a_blind_gain_but_never_add_support(self):
        for i, bad in enumerate(("1", "1/0")):
            with self.subTest(value=bad):
                self.root = self.root / str(i)
                self.root.mkdir()
                result = self.compare(
                    "['a'+str(seed)] * 2", "['b'+str(seed)] * 2",
                    candidate=f"def solve(data): return len(set(data)) if data else {bad}",
                )
                self.assertEqual(result["outcome"], "held")
                self.assertEqual(result["reason"], "control_regression")
                self.assertEqual(result["support"], 2 * confirmation.DRAWS)
                self.assertEqual(result["regressions"], 0)
                self.assertEqual(self.client.complete.call_count, 4)
                self.client.complete.reset_mock()

    def test_existing_control_miss_alone_cannot_veto_a_gain(self):
        result = self.compare(
            "['a'+str(seed)] * 2", "['b'+str(seed)] * 2",
            candidate="def solve(data): return len(data) if 'x' in data else len(set(data))",
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["support"], 2 * confirmation.DRAWS)

    def test_reversed_execution_detects_order_dependence(self):
        source = "seen = 0\ndef solve(data):\n    global seen\n    seen += 1\n    return seen"
        result = self.compare(
            "['x'+str(seed)] * 2", "['y'+str(seed)] * 2", candidate=source
        )
        self.assertEqual(result["reason"], "unreliable_execution")
        self.assertEqual(result["outcome"], "held")

    def test_unrelated_oracle_conflict_cannot_supply_credit(self):
        oracle = "def reference(data): return 42 if 'z' in data else len(set(data))"
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2", oracle=oracle
        )
        self.assertEqual(result["conflicts"], confirmation.DRAWS)
        self.assertEqual(result["reason"], "insufficient_support")

    def test_shared_error_requires_an_executable_contradiction_and_a_new_witness(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        invariant = "def violation(pair): return 'impossible' if pair[1]>len(pair[0]) else None"
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle=faulty, reconstruction=faulty, invariant=invariant,
            reconsideration=REFERENCE, assessment={}, citation='"unique words"',
        )
        self.assertEqual(result["outcome"], "confirmed")
        info = result["reference"]
        self.assertEqual(info["status"], "replaced")
        self.assertEqual(info["frozen"], digest(REFERENCE))
        self.assertEqual(len(info["shared_violations"]), 16)
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual(prompts[-1], {"goal": GOAL, "input": ["z", "z"]})
        again = prompts[-3]
        self.assertEqual(set(again), {
            "goal", "requirement", "input_type", "output_type", "unlabeled_inputs"
        })
        self.assertEqual(again["requirement"], "unique words")
        self.assertNotIn("impossible", str(again))
        for private in ("private", PROGRAM, GOOD, ADAPTER, CONTRACT):
            self.assertNotIn(private, str(prompts[-4:]))

    def test_shared_error_check_alone_cannot_elect_a_replacement(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle=faulty, invariant="def violation(pair): return 'too high' if pair[1]>10 else None",
            reconsideration=REFERENCE, assessment={"witness": '["same"]'},
        )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertEqual(result["reference"]["frozen"], digest(faulty))
        self.assertEqual(result["outcome"], "held")
        self.assertEqual(self.client.complete.call_count, 9)

    def test_uncleared_witness_cannot_replace_the_reference(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        check = "def violation(data): return 'maybe invalid' if data == ['z', 'z'] else None"
        with patch.dict(COMPATIBLE, input_check=check):
            result = self.compare(
                "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                oracle=faulty, invariant="def violation(p): return 'high' if p[1]>10 else None",
                reconsideration=REFERENCE, assessment={"witness": '["z","z"]'},
            )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertEqual(result["reference"]["frozen"], digest(faulty))
        self.assertFalse((self.root / "confirmation" / "prediction.json").exists())

    def test_shared_error_can_select_an_excluded_pilot_but_cannot_supply_its_label(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle=faulty,
            invariant="def violation(p): return 'bad' if p[1]>10 and '9' in p[0] else None",
            reconsideration=REFERENCE, assessment={"witness": "case_0"}, blind_prediction="2",
        )
        self.assertEqual(result["reference"]["pilot_witness"], "case_0")
        self.assertEqual(result["reference"]["status"], "replaced")
        self.assertEqual(result["outcome"], "confirmed")
        calls = self.client.complete.call_args_list
        self.assertNotIn("verified_output", calls[-2].args[0].response_schema["properties"])
        self.assertEqual(json.loads(calls[-2].args[0].prompt)["cases"], [["z", "9", "z", "9"]])
        witness = json.loads(calls[-2].args[0].prompt)["cases"][0]
        self.assertEqual(json.loads(calls[-1].args[0].prompt), {"goal": GOAL, "input": witness})
        groups = json.loads((self.root / "confirmation/cases.json").read_text())["groups"]
        self.assertTrue(all(witness not in group for group in groups.values()))

    def test_shared_contradiction_can_guide_one_fresh_implementation_from_the_check(self):
        wrong = "def reference(data): return 42 if 'z' in data else len(set(data))"
        draft = "def reference(data): return 21 if 'z' in data else len(set(data))"
        invariant = "def violation(p): return 'bad' if p[1]>10 else None"
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle=wrong, invariant=invariant,
            reconsideration=draft, revision=REFERENCE, assessment={},
        )
        self.assertEqual(result["reference"]["status"], "replaced")
        self.assertEqual(result["reference"]["revision"], digest(REFERENCE))
        self.assertEqual(result["outcome"], "confirmed")
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        (retry,) = [p for p in prompts if "check" in p]
        self.assertEqual(set(retry), {
            "goal", "input_type", "output_type", "requirement", "unlabeled_inputs", "check",
        })
        self.assertEqual(retry["check"], invariant)
        self.assertTrue(all(x[0] == "z" for x in retry["unlabeled_inputs"]))
        self.assertEqual(prompts[-1], {"goal": GOAL, "input": ["z", "z"]})
        for secret in (wrong, draft, ADAPTER, PROGRAM, GOOD, "private", "expected"):
            self.assertNotIn(secret, str(retry))

    def test_revising_a_failed_check_does_not_relax_the_witness_or_pilot_veto(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        for i, (draft, status) in enumerate((
            (faulty, "unresolved"),
            (REFERENCE, "unresolved"),
            ("def reference(data): return 0 if data and data[0].startswith('y') else len(set(data))",
             "new_conflict"),
        )):
            with self.subTest(status=status):
                self.root = self.root / str(i)
                self.root.mkdir()
                self.client.complete.reset_mock()
                result = self.compare(
                    "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                    oracle=faulty, invariant="def violation(p): return 'bad' if p[1]>10 else None",
                    reconsideration=faulty, revision=draft, assessment={"witness": '["same"]'},
                )
                prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
                self.assertEqual(sum("check" in p for p in prompts), 1)
                self.assertEqual(result["reference"]["status"], status)
                self.assertEqual(result["reference"]["frozen"], digest(faulty))
                self.assertEqual(result["outcome"], "held")

    def test_uncertain_revision_dispatch_cannot_be_retried_or_scored(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        with self.assertRaises(DispatchError):
            self.compare(
                "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                oracle=faulty, invariant="def violation(p): return 'bad' if p[1]>10 else None",
                reconsideration=faulty, revision=DispatchError("pending"),
            )
        self.assertFalse((self.root / "confirmation/cases.json").exists())

    def test_property_rejecting_agreed_inputs_cannot_reopen_the_reference(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            invariant="def violation(pair): return 'reject all'",
        )
        self.assertEqual(result["reference"]["status"], "corroborated")
        self.assertEqual(self.client.complete.call_count, 6)
        self.assertEqual(result["outcome"], "held")

    def test_counterexample_colliding_with_private_input_is_never_forwarded(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            invariant="def violation(pair): return 'impossible' if pair[1]>len(pair[0]) else None",
            reconsideration=REFERENCE, assessment={"witness": '["private"]'},
        )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertEqual(result["reference"]["witness"], digest('["private"]'))
        self.assertFalse((self.root / "confirmation/prediction.json").exists())
        for call in self.client.complete.call_args_list:
            self.assertNotIn("private", call.args[0].prompt)

    def test_reconsideration_must_fix_the_check_and_preserve_uncontested_pilots(self):
        faulty = "def reference(data): return 42 if 'z' in data else len(set(data))"
        for i, (draft, status) in enumerate((
            (faulty, "unresolved"),
            ("def reference(data): return 0 if data and data[0].startswith('y') else len(set(data))",
             "new_conflict"),
        )):
            with self.subTest(status=status):
                self.root = self.root / str(i)
                self.root.mkdir()
                result = self.compare(
                    "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                    oracle=faulty, invariant="def violation(pair): return 'bad' if pair[1]>10 else None",
                    reconsideration=draft,
                )
                self.assertEqual(result["reference"]["status"], status)
                self.assertEqual(result["reference"]["frozen"], digest(faulty))
                self.assertFalse((self.root / "confirmation/assessment.json").exists())

    def test_only_blind_evidence_can_replace_a_faulty_independent_reference(self):
        mistaken = "def reference(data): return len(data) if 'z' in data else len(set(data))"
        result = self.compare(
            "(['private'] if seed == 0 else ['x','x'] if seed == 1 else "
            "['z'] * 2 if seed < 16 else ['z',str(seed)] * 2)",
            "['y'+str(seed)] * 2",
            oracle=mistaken,
            reconstruction=REFERENCE,
            assessment={},
        )
        self.assertEqual(result["outcome"], "confirmed")
        info = result["reference"]
        self.assertEqual(info["status"], "replaced")
        self.assertEqual(info["conflicts"], 1)
        self.assertEqual(info["frozen"], digest(REFERENCE))
        folder = self.root / "confirmation"
        self.assertEqual(json.loads((folder / "reference.json").read_text()), info)
        blind, review = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list[-2:]]
        self.assertEqual(blind, {
            "goal": GOAL, "input_type": "array", "output_type": "any",
            "unlabeled_inputs": [["z", "z"]],
        })
        self.assertEqual(set(review), {"goal", "sources", "cases"})
        self.assertEqual(set(review["sources"]), {mistaken, REFERENCE})
        self.assertEqual(review["cases"], [["z", "z"]])
        for secret in (PROGRAM, GOOD, "private", ADAPTER, CONTRACT):
            self.assertNotIn(secret, str(review))
        cases = json.loads((folder / "cases.json").read_text())
        self.assertEqual(cases["oracle"], cases["expected"])

    def test_selected_pilot_requires_a_blind_prediction_and_excludes_its_label(self):
        result = self.compare(
            "['z'] * 2 if seed < 16 else ['z',str(seed)] * 2",
            "['y'+str(seed)] * 2",
            oracle="def reference(data): return len(data) if 'z' in data else len(set(data))",
            reconstruction=REFERENCE,
            assessment={"witness": "case_0", "verified_output": "2"},
            blind_prediction="1",
        )
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["reference"]["pilot_witness"], "case_0")
        self.assertEqual(result["reference"]["frozen"], digest(REFERENCE))
        request = self.client.complete.call_args_list[-1].args[0]
        self.assertEqual(request.response_schema["required"], ("calculation", "verified_output"))
        prediction = json.loads(request.prompt)
        self.assertEqual(prediction, {"goal": GOAL, "input": ["z", "z"]})
        cases = json.loads((self.root / "confirmation" / "cases.json").read_text())
        self.assertNotIn(["z", "z"], cases["groups"]["ordinary"])

    def test_bare_prediction_cannot_settle_a_disputed_pilot(self):
        faulty = "def reference(data): return len(data) if 'z' in data else len(set(data))"
        result = self.compare(
            "['z'] * 2 if seed < 16 else ['z',str(seed)] * 2",
            "['y'+str(seed)] * 2",
            oracle=faulty, reconstruction=REFERENCE,
            assessment={"witness": "case_0"}, blind_prediction="1", calculation="  ",
        )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertEqual(result["reference"]["frozen"], digest(faulty))
        self.assertEqual(result["outcome"], "held")

    def test_unknown_pilot_id_cannot_trigger_prediction_or_replace_the_reference(self):
        result = self.compare(
            "['z'] * 2 if seed < 16 else ['z',str(seed)] * 2",
            "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction=REFERENCE,
            assessment={"witness": "case_1"},
        )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertNotIn("pilot_witness", result["reference"])
        self.assertEqual(result["contrasts"], {"ordinary": ["declined"]})
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual(len(prompts), 7)
        self.assertFalse(any(set(prompt) == {"goal", "input"} for prompt in prompts))
        self.assertEqual(result["outcome"], "held")

    def test_cannot_choose_an_echo_of_the_grader_without_a_verified_witness(self):
        self.project.binding = ADAPTER.replace(
            "return len(set(data))", "return len(data) if 'z' in data else len(set(data))"
        )
        echo = "def reference(data): return len(data) if 'z' in data else len(set(data))"
        for index, response in enumerate((
            {}, {"verified_output": ""}, {"verified_output": "3"}, {"verified_output": "true"},
            {"verified_output": "2", "requirement": "invented"},
            {"verified_output": "2", "witness": "not supplied"},
        )):
            with self.subTest(response=response):
                self.root = self.root / str(index)
                self.root.mkdir()
                result = self.compare(
                    "['z'] * 2 if seed < 16 else ['z',str(seed)] * 2",
                    "['y'+str(seed)] * 2",
                    initial=GOOD,
                    candidate=PROGRAM,
                    reconstruction=echo,
                    assessment=response,
                )
                audit = result["reference"]
                self.assertEqual(audit["status"], "unresolved" if response else "retained")
                self.assertEqual(audit["frozen"], digest(REFERENCE))
                self.assertEqual(result["reason"], "oracle_conflict")

    def test_invalid_reconstruction_gets_no_retries_or_control_hints(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction="def reference(data): return 42",
        )
        self.assertEqual(result["reference"]["status"], "invalid_reconstruction")
        self.assertEqual(self.client.complete.call_count, 5)
        self.assertEqual(result["reason"], "insufficient_support")

    def test_truncated_reconstruction_gets_one_blind_format_recovery(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction=(receipt({}, raw_finish_reason="length"), receipt({"source": REFERENCE})),
            assessment={"witness": "case_0"}, blind_prediction="2",
        )
        self.assertEqual(result["reference"]["status"], "replaced")
        self.assertTrue(result["reference"]["invalid_response"])
        self.assertEqual(result["outcome"], "confirmed")
        calls = self.client.complete.call_args_list
        self.assertEqual(calls[4].args[0].prompt, calls[5].args[0].prompt)
        self.assertNotEqual(calls[4].args[0].system, calls[5].args[0].system)

    def test_two_truncations_cannot_replace_the_oracle(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction=(receipt({}, raw_finish_reason="length"),) * 2,
        )
        self.assertEqual(result["reference"]["status"], "invalid_reconstruction")
        self.assertEqual(result["outcome"], "held")
        self.assertEqual(self.client.complete.call_count, 6)

    def test_inconclusive_prediction_can_use_an_independent_executable_check(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction=REFERENCE,
            assessment={"witness": '["same"]'},
            invariant=(
                "def violation(pair):\n"
                "    if pair[1] > len(pair[0]): return 'more words than inputs'"
            ),
        )
        audit = result["reference"]
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(audit["status"], "replaced")
        self.assertEqual(len(audit["violations"]), 16)
        prompt, check = [c.args[0] for c in self.client.complete.call_args_list[-2:]]
        self.assertEqual(prompt.prompt, check.prompt)
        self.assertNotIn("same", check.prompt)
        self.assertNotIn("private", check.prompt)

    def test_dominance_check_requires_consistency_in_both_directions(self):
        for i, (code, status) in enumerate((
            ("def refute(p): return 'not distinct' if p[2] == len(set(p[0])) < p[1] else None",
             "replaced"),
            ("def refute(p): return 'always prefer the second'", "unresolved"),
            ("def refute(p): return 'equal' if p[1] == p[2] else None", "unresolved"),
        )):
            self.root = self.root / str(i)
            self.root.mkdir()
            result = self.compare(
                "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
                reconstruction=REFERENCE, assessment={"witness": '["same"]'}, invariant=code,
            )
            self.assertEqual(result["reference"]["check"], "refute")
            self.assertEqual(result["reference"]["status"], status)
            self.assertEqual(result["outcome"] == "confirmed", status == "replaced")

    def test_invariant_cannot_change_reference_by_role_or_rejecting_both(self):
        for i, invariant in enumerate((
            "def violation(pair): return 'reject all'",
            (
                "seen = 0\ndef violation(pair):\n    global seen\n    seen += 1\n"
                "    if seen % 2: return 'position'"
            ),
            "def violation(pair): raise ValueError('no evidence')",
        )):
            with self.subTest(invariant=invariant):
                self.root = self.root / str(i)
                self.root.mkdir()
                result = self.compare(
                    "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                    oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
                    reconstruction=REFERENCE,
                    assessment={"verified_output": "7"},
                    invariant=invariant,
                )
                self.assertEqual(result["reference"]["status"], "unresolved")
                self.assertEqual(result["outcome"], "held")

    def test_reconstruction_cannot_trade_a_known_disagreement_for_a_new_one(self):
        result = self.compare(
            "['z',str(seed)] * 2", "['y',str(seed)] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction="def reference(data): return 42 if 'y' in data else len(set(data))",
        )
        self.assertEqual(result["reference"]["status"], "new_conflict")
        self.assertEqual(self.client.complete.call_count, 5)
        self.assertEqual(result["outcome"], "held")

    def test_even_a_rejected_witness_is_excluded_from_formal_credit(self):
        result = self.compare(
            "['z',str(seed)] * 2",
            "['pilot'] if seed < 16 else ['coincidence'] * 2",
            oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
            reconstruction=REFERENCE,
            assessment={"witness": '["coincidence","coincidence"]'},
        )
        self.assertEqual(result["reference"]["status"], "unresolved")
        self.assertEqual(result["sizes"]["stress"], 0)
        self.assertEqual(result["reason"], "insufficient_fresh_cases")
        self.assertFalse((self.root / "confirmation" / "cases.json").exists())

    def test_only_protected_or_exposed_disagreements_never_trigger_investigation(self):
        result = self.compare(
            "['b','a','b'] if seed < 16 else ['a'+str(seed)] * 2",
            "['trial'] * 2 if seed < 16 else ['b'+str(seed)] * 2",
            exposed=[canonical_json(["trial", "trial"])],
            oracle=(
                "def reference(data): "
                "return 42 if data in (['b','a','b'], ['trial','trial']) else len(set(data))"
            ),
        )
        self.assertEqual(result["reference"]["pilots"], 0)
        self.assertEqual(result["reference"]["status"], "unchallenged")
        self.assertEqual(result["pilot_differences"], {"ordinary": 0, "stress": 0})
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual([p["public_differences"] for p in prompts if "public_differences" in p],
                         [[["one", "one"]]] * 2)
        self.assertEqual(result["outcome"], "confirmed")

    def test_formal_conflict_never_reopens_reference_selection(self):
        result = self.compare(
            "['a' if seed < 16 else 'z',str(seed)] * 2", "['y'+str(seed)] * 2",
            oracle="def reference(data): return len(data) if 'z' in data else len(set(data))",
        )
        self.assertEqual(result["reason"], "oracle_conflict")
        self.assertEqual(result["reference"]["status"], "unchallenged")
        self.assertEqual(self.client.complete.call_count, 4)

    def test_uncertain_assessment_charge_stops_before_scoring(self):
        with self.assertRaises(DispatchError):
            self.compare(
                "['z',str(seed)] * 2", "['y'+str(seed)] * 2",
                oracle="def reference(data): return 42 if 'z' in data else len(set(data))",
                reconstruction=REFERENCE, assessment=DispatchError("pending"),
            )
        self.assertFalse((self.root / "confirmation" / "cases.json").exists())

    def test_single_frozen_comparison_exposes_no_candidate_or_private_example(self):
        result = self.compare("['u'+str(seed)] * 2", "['v'+str(seed)] * 2")
        self.assertEqual(result["outcome"], "confirmed")
        path = self.root / "confirmation"
        plan = json.loads((path / "plan.json").read_text())
        self.assertEqual(result["plan"], digest(canonical_json(plan)))
        self.assertEqual(plan["initial"], digest(PROGRAM))
        self.assertEqual(plan["candidate"], digest(GOOD))
        prompts = [call.args[0].prompt for call in self.client.complete.call_args_list]
        first = json.loads((path / "cases.json").read_text())["groups"]["ordinary"][0]
        for secret in (
            "private",
            digest(GOOD),
            PROGRAM,
            GOOD,
            first[0],
            str(plan["seed"]),
        ):
            self.assertNotIn(secret, str(prompts))
        with self.assertRaises(FileExistsError):
            self.compare("[]", "[]")
        self.assertEqual(len(prompts), 4)

    def test_exhausted_pilot_distinguishes_grader_errors_without_leaking_them(self):
        self.project.binding = (
            "def reference(data):\n"
            "    if data[0]: raise ValueError('sensitive')\n"
            "    return 1"
        )
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            *(receipt({"source": "def generate(seed): return [seed]"}) for _ in range(3)),
        ]
        result = confirmation.confirm(
            self.client, "model", self.root / "confirmation", self.project, PROGRAM, GOOD, set()
        )
        self.assertEqual(result["reason"], "pilot_grading_failed")
        self.assertEqual(result["outcome"], "held")
        self.assertEqual((result["pilot_errors"], result["pilot_inputs"]), (15, 16))
        self.assertEqual(self.client.complete.call_count, 4)
        for call in self.client.complete.call_args_list:
            self.assertNotIn("sensitive", call.args[0].prompt)
            self.assertNotIn("pilot_errors", call.args[0].prompt)
        self.assertFalse((self.root / "confirmation/cases.json").exists())

    def test_preflight_errors_do_not_leak_private_details_or_retry_ambiguous_calls(
        self,
    ):
        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): raise ValueError('sensitive')"}),
            DispatchError("pending"),
        ]
        with self.assertRaises(DispatchError):
            confirmation.confirm(
                self.client,
                "model",
                self.root / "blocked",
                self.project,
                PROGRAM,
                GOOD,
                set(),
            )
        request = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertNotIn("sensitive", request["preparation_error"])
        self.assertEqual(self.client.complete.call_count, 3)


class PreparationTests(unittest.TestCase):
    def test_string_controls_do_not_decode_twice_and_can_detect_stale_answers(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(checks, "invoke", run_fixture),
        ):
            client = Mock()
            client.complete.return_value = receipt(
                {
                    "correct_0": "null",
                    "wrong_0": "null",
                    "correct_1": "123",
                    "wrong_1": "123",
                }
            )
            _, controls, confirmation = author.independent_controls(
                "image",
                "Return the input",
                "def reference(data): return data",
                "text",
                [["one", "null"], ["two", "123"]],
                [{"answer": "null"}, {"answer": "123"}],
                Path(tmp),
                "model",
                client,
            )
            self.assertIsNone(confirmation)
            self.assertEqual(controls, [["null", "null", "123"], ["123", "123", "null"]])
            self.assertEqual(
                len(
                    json.loads(client.complete.call_args.args[0].prompt)["text_fields"]
                ),
                4,
            )
