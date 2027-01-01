"""Exercise real freezing, calibration, selection and rollback with offline model receipts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from agentpilot.project import author, checks, coverage, environment, evolution, sandbox
from agentpilot.project.alternatives import (
    Alternative,
    reassess,
    valid_rejection,
    weak_gain,
)
from agentpilot.project.calibration import Calibration, Rejected, Revision, inputs
from agentpilot.project.evidence import Census
from agentpilot.project.models import DispatchError, InvalidResponse
from agentpilot.project.prepare import digest, prepare
from agentpilot.project.properties import grounded_requirement, reconstruct, refutes
from agentpilot.project.proposals import (
    Proposal,
    investigate,
    propose,
    search_differences,
)
from agentpilot.project.repository import Repository
from agentpilot.project.sandbox import ExecutionFailure
from test_project_adapter import (
    ADAPTER,
    COMPATIBLE,
    GOAL,
    PROGRAM,
    receipt,
    run_fixture,
)

REFERENCE = "def reference(data): return len(set(data))"
GOOD = "def solve(data): return len(set(data))"
WEAK = "def solve(data): return len({v.lower() for v in data})"
FOLDED = WEAK.replace("solve", "reference")
MIXED = (
    ADAPTER.replace('["one", "one"]', '["ONE", "one"]')
    .replace('["b", "a", "b"]', '["private-b", "private-B"]')
    .replace("return len(set(data))", "return len({v.lower() for v in data})")
)


def probe(value, expected):
    return {"dimension": "case sensitivity", "input": value, "expected": expected}


def plan(action, *cases, trust="use"):
    return receipt(
        {
            "trust": trust,
            "next_action": action,
            "diagnosis": "Inspect the observed gap.",
            "requirement": "unique words",
            "probes": json.dumps(cases),
        }
    )


def finding(*cases):
    return receipt({"finding": "Verify exact spelling.", "trials": json.dumps(cases)})


def confirmation_drafts():
    return [
        receipt(COMPATIBLE),
        receipt({"source": "def generate(seed): return ['ordinary'+str(seed)] * 2"}),
        receipt({"source": "def generate(seed): return ['stress'+str(seed)] * 3"}),
        receipt({"source": REFERENCE}),
    ]


def derivation(source="def derive(data): return len(set(data))"):
    return receipt({
        "decision": "compute" if source else "abstain",
        "requirement": "unique words", "finding": "Count distinct strings.",
        "source": source,
    })


def experiment(*cases, invariant="", simulate="no", shortcut=""):
    return receipt(
        {
            "hypothesis": "Changing spelling can change the number of unique words.",
            "invariant": invariant,
            "simulate": simulate,
            "shortcut": shortcut,
            "requirement": "unique words",
            "trials": json.dumps(cases),
        }
    )


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(author, "invoke", run_fixture))
        self.enterContext(patch.object(checks, "invoke", run_fixture))
        self.enterContext(
            patch("agentpilot.project.prepare.resolve_image", return_value="image")
        )
        self.client = Mock()
        self.experiment = self.enterContext(
            patch.object(evolution, "investigate", side_effect=lambda *args: {})
        )
        self.provider = self.enterContext(
            patch.object(evolution, "provider", return_value=self.client)
        )

    def context(self, program=PROGRAM, adapter=ADAPTER, mode="both"):
        contract, suite, controls = checks.design("image", GOAL, adapter)
        return Calibration(
            self.client,
            "model",
            self.root,
            "image",
            contract,
            suite,
            controls,
            adapter,
            program,
            mode,
        )

    def seed(self, program=PROGRAM, adapter=ADAPTER):
        code, grading = self.root / "code.py", self.root / "grader.py"
        code.write_text(program)
        grading.write_text(adapter)
        return Path(
            prepare(
                goal=GOAL,
                program=code,
                adapter=grading,
                model="model",
                output=self.root / "seed",
            )["config"]
        )

    def test_generated_only_auto_and_explicit_scopes(self):
        self.assertEqual(evolution.resolve_mode("auto", {}), "fixed")
        self.assertEqual(
            evolution.resolve_mode("auto", {"evaluation_origin": "supplied"}), "fixed"
        )
        self.assertEqual(
            evolution.resolve_mode("auto", {"evaluation_origin": "generated"}), "both"
        )
        self.client.complete.return_value = plan("repair_evaluator")
        with self.assertRaisesRegex(InvalidResponse, "invalid structured response"):
            propose(
                self.client,
                "model",
                self.root,
                mode="tasks",
                goal=GOAL,
                contract="text",
                source=GOOD,
                development={},
                history=[],
            )
        action = self.client.complete.call_args.args[0].response_schema["properties"]["next_action"]
        self.assertEqual(set(action["enum"]), {"continue_program_rsi", "add_tasks"})

    def test_fixed_has_no_outer_calls_or_writes_to_source(self):
        config = self.seed()
        snapshot = config.parent / "evaluation/snapshot.json"
        before = snapshot.read_bytes()
        with patch.object(evolution, "run_batch", return_value=self.batch()) as run:
            out = evolution.evolve(
                config=config, output=self.root / "fixed", batches=2, confirmation_model="unused",
            )
        self.assertIsNone(out["confirmation_model"])
        self.assertEqual(run.call_count, 2)
        version = evolution.Project.read(out["config"])
        self.assertEqual(evolution.resolve_mode("auto", version.snapshot), "fixed")
        self.assertEqual(
            run.call_args_list[0].kwargs["run_id"],
            run.call_args_list[1].kwargs["run_id"],
        )
        self.assertEqual(out["decisions"], [])
        self.assertFalse(version.snapshot["screen_feedback"])
        self.assertNotIn("confirmation", out)
        self.assertEqual(before, snapshot.read_bytes())
        self.provider.assert_not_called()
        self.experiment.assert_not_called()
        with self.assertRaises(FileExistsError):
            evolution.evolve(config=config, output=self.root / "fixed", batches=1)

    def test_shared_mistake_requires_blind_confirmation_and_a_fresh_comparison(self):
        self.experiment.side_effect = investigate
        config = self.seed(
            WEAK, ADAPTER.replace("len(set(data))", "len({v.lower() for v in data})")
        )
        self.client.complete.side_effect = [
            experiment(probe(["alpha", "beta"], 2), probe(["a", "A"], 2)),
            receipt({"source": REFERENCE}),
            finding(),
            plan("repair_evaluator", "trial_1"),
            receipt({"case_0": "accept"}),
            receipt(COMPATIBLE),
            receipt({"source": REFERENCE}),
            receipt({"case_0": '["alpha","beta"]'}),
            receipt({"case_0": '["Fresh","fresh"]'}),
            derivation(),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            report = evolution.evolve(
                config=config, output=self.root / "result", mode="both", batches=1
            )
        (decision,) = report["decisions"]
        self.assertEqual(decision["trials"], 2)
        self.assertEqual(decision["evidence"], "confirmed_reference_error")
        self.assertEqual(decision["shared_errors"], 1)
        self.assertEqual(decision["added"], 1)
        self.assertEqual(report["selected"], report["initial"])
        self.assertEqual(report["scores"][report["selected"]]["comparison"], 2)
        prompts = [
            json.loads(call.args[0].prompt)
            for call in self.client.complete.call_args_list
        ]
        self.assertNotIn("expected", json.dumps(prompts[0]))
        blind_fields = {"goal", "highlighted_clause", "unlabeled_inputs"}
        self.assertEqual(set(prompts[1]), blind_fields)
        self.assertEqual(set(prompts[2]), {"goal", "conflicts"})
        self.assertEqual(set(prompts[6]), blind_fields)
        self.assertEqual(prompts[9], {"goal": GOAL, "inputs": [["a", "A"]]})
        self.assertEqual(
            prompts[3]["experiment"]["contradictions"],
            [
                {
                    "expected_equal": ["trial_0", "trial_1"],
                    "different_results_from": ["program", "grader"],
                }
            ],
        )
        row = prompts[3]["experiment"]["trials"]["trial_1"]
        self.assertEqual(row["program"], row["grader"])
        self.assertEqual(row["program"], {"answer": 1})
        self.assertEqual(row["simulation"], {"answer": 2})
        self.assertEqual(prompts[4]["checks"]["case_0"]["expected"], 2)
        self.assertNotIn("private", json.dumps(prompts))
        self.assertNotIn("Fresh", json.dumps(prompts))

    def test_diagnostics_do_not_reveal_protected_cases_or_publish_predictions(self):
        self.experiment.side_effect = investigate
        config = self.seed(GOOD)
        self.client.complete.side_effect = [
            experiment(probe(["private"], 42)),
            plan("continue_program_rsi"),
            experiment(probe(["x", "x"], 42)),
            plan("continue_program_rsi"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config, output=self.root / "diag", mode="both", batches=2
            )
        self.assertEqual(out["versions"], [])
        for i in (1, 3):
            payload = json.loads(self.client.complete.call_args_list[i].args[0].prompt)
            self.assertEqual(payload["experiment"], {})
        self.assertFalse(list((self.root / "diag").rglob("observations.json")))

    def test_predictions_cannot_override_a_locked_reference(self):
        self.experiment.side_effect = investigate
        config = self.seed(WEAK, MIXED)
        self.client.complete.side_effect = [
            experiment(probe(["i", "I"], 2)),
            receipt({"source": REFERENCE}),
            finding(),
            plan("add_tasks", "trial_0"),
            receipt({"case_0": "accept"}),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            result = evolution.evolve(
                config=config,
                output=self.root / "locked",
                mode="tasks",
                batches=1,
                reviews=1,
            )
        self.assertIn("locked", result["decisions"][0]["feedback"])
        self.assertFalse(result["versions"])

    def test_no_paid_call_after_unresolved_simulation(self):
        self.experiment.side_effect = investigate
        config = self.seed(GOOD)
        self.client.complete.side_effect = [
            experiment(probe(["z"], 0)),
            DispatchError("unresolved"),
        ]
        with (
            patch.object(evolution, "run_batch") as run,
            self.assertRaises(DispatchError),
        ):
            evolution.evolve(
                config=config, output=self.root / "interrupted", mode="both", batches=1
            )
        run.assert_not_called()
        self.assertEqual(self.client.complete.call_count, 2)

    def test_existing_grader_can_change_without_changing_a_single_input(self):
        ctx = self.context(GOOD, MIXED, "evaluator")
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            derivation(),
        ]
        revision = ctx.verify(Proposal("repair_evaluator", "investigate", ()))
        self.assertTrue(revision.evaluator_changed)
        self.assertEqual(revision.shared_errors, 0)
        self.assertEqual(revision.changed_answers, 2)
        self.assertEqual(inputs(ctx.suite), inputs(revision.suite))
        self.assertNotEqual(revision.suite.suite_id, ctx.suite.suite_id)
        for call in self.client.complete.call_args_list:
            self.assertNotIn("private", call.args[0].prompt)
            self.assertNotIn(GOOD, call.args[0].prompt)

    def test_repair_by_case_id_requests_a_blind_recomputation(self):
        ctx = self.context(WEAK, MIXED, "evaluator")
        dev = checks.measure("image", WEAK, ctx.suite.development)
        key = next(iter(dev))
        self.client.complete.side_effect = [
            plan("repair_evaluator", key),
            receipt({"source": REFERENCE}),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            derivation(),
        ]
        draft = propose(
            self.client,
            "model",
            self.root,
            mode="evaluator",
            goal=GOAL,
            contract=ctx.contract,
            source=WEAK,
            development=dev,
            history=[],
        )
        result = ctx.verify(draft)
        self.assertEqual(result.shared_errors, 1)
        self.assertEqual(inputs(result.suite), inputs(ctx.suite))
        blind = json.loads(self.client.complete.call_args_list[1].args[0].prompt)
        self.assertEqual(blind["unlabeled_inputs"], [dev[key]["input"]])
        self.assertNotIn("expected", json.dumps(blind))

    def test_empty_repair_audits_public_trials_without_assuming_the_prediction(self):
        self.experiment.side_effect = investigate
        config = self.seed(
            WEAK, ADAPTER.replace("len(set(data))", "len({v.lower() for v in data})")
        )
        self.client.complete.side_effect = [
            experiment(probe(["a", "A"], 42)),
            receipt({"source": REFERENCE}),
            finding(),
            plan("repair_evaluator"),
            receipt({"case_0": "accept"}),
            receipt(COMPATIBLE),
            receipt({"source": REFERENCE}),
            receipt({"case_0": '["Z","z"]'}),
            derivation(),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            result = evolution.evolve(
                config=config, output=self.root / "recheck", mode="both", batches=1
            )
        self.assertEqual(result["decisions"][0]["shared_errors"], 1)
        last = json.loads(self.client.complete.call_args_list[-1].args[0].prompt)
        self.assertEqual(last, {"goal": GOAL, "inputs": [["a", "A"]]})

    def test_unrelated_relabeling_fails_blind_review_despite_two_matching_authors(self):
        binding = MIXED.replace('["empty", [],', '["single", ["lone"],').replace(
            '["private"]', '["private", "unseen"]'
        )
        ctx = self.context(GOOD, binding)
        # Both authors correct the mixed spelling but accidentally miscount a single word.
        shared = "def reference(data): return 3 if len(data) == 1 else len(set(data))"
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": shared}),
            receipt({"source": shared}),
            derivation(),
        ]
        with self.assertRaisesRegex(Rejected, "Blind calculation"):
            ctx.verify(
                Proposal("repair_evaluator", "check", (probe(["ONE", "one"], 2),))
            )
        prompt = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(prompt, {"goal": GOAL, "inputs": [["ONE", "one"], ["lone"]]})

    def test_wrong_third_calculation_cannot_reverse_a_repair(self):
        ctx = self.context(WEAK, MIXED)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}), receipt({"source": REFERENCE}),
            receipt({"source": REFERENCE}),
            derivation("def derive(data): return len({s.lower() for s in data})"),
        ]
        with self.assertRaisesRegex(Rejected, "Blind calculation"):
            ctx.verify(Proposal("repair_evaluator", "check", (probe(["ONE", "one"], 2),)))
        self.assertEqual(self.client.complete.call_count, 4)

    def test_requested_derivation_receives_only_disputed_public_inputs(self):
        ctx = self.context(WEAK, MIXED)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}), receipt({"source": REFERENCE}),
            receipt({"source": REFERENCE}),
            derivation("def derive(data): return len(dict.fromkeys(data))"),
        ]
        revision = ctx.verify(Proposal("repair_evaluator", "check", (probe(["ONE", "one"], 2),)))
        self.assertTrue(revision.evaluator_changed)
        self.assertEqual(revision.shared_errors, 1)
        self.assertEqual(
            json.loads(self.client.complete.call_args.args[0].prompt),
            {"goal": GOAL, "inputs": [["ONE", "one"]]},
        )

    def test_unparseable_blind_computation_gets_only_public_inputs_once(self):
        path = self.root / "derivation.json"
        self.client.complete.side_effect = [
            derivation("Count unique words in a list"),
            receipt({"source": "def derive(data): return len(set(data))"}),
        ]
        for _ in range(2):
            self.assertTrue(reconstruct(
                self.client, "model", path, "image", GOAL,
                [(["one", "one"], 1)], [(["unseen"], 1)],
            ))
        self.assertEqual(self.client.complete.call_count, 2)
        self.assertTrue((self.root / "derivation-syntax.json").is_file())
        for call in self.client.complete.call_args_list:
            self.assertEqual(
                json.loads(call.args[0].prompt),
                {"goal": GOAL, "inputs": [["one", "one"]]},
            )

    def test_syntax_retry_cannot_relax_grounding_or_answer_checks(self):
        for i, draft in enumerate(("", "bad syntax", "def derive(data): return 1")):
            with self.subTest(draft=draft):
                self.client.reset_mock()
                self.client.complete.side_effect = [
                    derivation("not executable Python"), receipt({"source": draft}),
                ]
                self.assertFalse(reconstruct(
                    self.client, "model", self.root / f"retry-{i}.json", "image", GOAL,
                    [(["one"], 1)], [([], 0)],
                ))
                self.assertEqual(self.client.complete.call_count, 2)
        self.client.reset_mock()
        self.client.complete.side_effect = [receipt({
            "decision": "compute", "finding": "Unrelated", "requirement": "unrelated",
            "source": "invalid Python",
        })]
        self.assertFalse(reconstruct(
            self.client, "model", self.root / "ungrounded.json", "image", GOAL,
            [(["one"], 1)], [([], 0)],
        ))
        self.client.complete.assert_called_once()

    def test_ambiguity_cannot_trigger_an_executable_tie_break(self):
        ctx = self.context(WEAK, MIXED)
        self.client.complete.return_value = derivation("")
        updated = self.context(GOOD, MIXED.replace("len({v.lower() for v in data})", "len(set(data))"))
        with self.assertRaisesRegex(Rejected, "Blind calculation"):
            ctx.review_corrections(updated.suite)
        self.client.complete.assert_called_once()

    def test_blind_calculation_can_use_the_public_signature_without_answer_selection(self):
        for i, (source, accepted) in enumerate((
            (GOOD, True),
            (WEAK, False),
            (GOOD + "\ndef derive(data): return 0", False),
            (GOOD + "\ndef derive(data): raise ValueError()", False),
            (WEAK + "\ndef derive(data): return len(set(data))", True),
        )):
            with self.subTest(source=source):
                self.client.complete.return_value = derivation(source)
                self.assertEqual(reconstruct(
                    self.client, "model", self.root / f"entry-{i}.json", "image", GOAL,
                    [(["ONE", "one"], 2)], [([], 0)],
                ), accepted)
        self.assertEqual(self.client.complete.call_count, 5)

    def test_derivation_requires_unique_exact_stable_results_and_unchanged_controls(self):
        for i, (body, expected) in enumerate((
            ("return []", False), ("return [1, 2]", False),
            ("return True if data else 0", False), ("return 1", False),
            ("return len(set(data))", True),
            ("return int(len(seen) == 1) if not seen.append(data) else None", False),
        )):
            self.client.complete.return_value = receipt({
                "decision": "compute",
                "requirement": "unique words", "finding": "Count distinct values.",
                "source": "seen=[]\ndef derive(data): " + body,
            })
            self.assertEqual(reconstruct(
                self.client, "model", self.root / f"derive-{i}.json", "image", GOAL,
                [(["one"], 1)], [([], 0)],
            ), expected)

    def test_shortcut_survives_old_tasks_and_surfaces_an_unscored_coverage_gap(self):
        ctx = self.context(GOOD)
        dev = checks.measure("image", GOOD, ctx.suite.development)
        question = {"shortcut_source": WEAK}
        ctx.test_shortcut(question, dev)
        self.assertEqual(question, {"shortcut": "survived_development"})
        ctx.simulation = REFERENCE
        ctx.coverage = (("distinguish case", ["A", "a"]),)
        ctx.simulate(question, explore=True, development=dev)
        trial = question["trials"]["trial_0"]
        self.assertEqual(trial["shortcut"], {"answer": 1})
        self.assertEqual(trial["simulation"], {"answer": 2})
        self.assertNotIn("expected", trial["prediction"])
        control = probe(["A", "a"], 2)
        self.assertEqual(ctx.challenge(ctx.suite, [control]), (WEAK, [control]))
        self.client.complete.assert_not_called()

    def test_negative_control_cannot_invalidate_real_experiments(self):
        for mutant, verdict in ((PROGRAM, "already_detected"), ("not code!", "invalid")):
            ctx = self.context(GOOD)
            dev = checks.measure("image", GOOD, ctx.suite.development)
            experiment = {"shortcut_source": mutant, "trials": {}}
            ctx.test_shortcut(experiment, dev)
            self.assertIsNone(ctx.shortcut)
            self.assertEqual(experiment, {"shortcut": verdict, "trials": {}})

    def test_disproof_needs_a_verbatim_clause_even_if_it_has_quote_marks(self):
        for index, (quote, accepted) in enumerate((
            ('"unique words"', True), ("“unique words”", True),
            ("‘unique ... words’", False), ('"unique words\'', False), ('"  "', False),
            ("unique ... words", False), ("different words", False),
        )):
            with self.subTest(quote=quote):
                self.client.complete.return_value = receipt({
                    "requirement": quote, "finding": "Use distinct strings.",
                    "invariant": "def violation(p): return 'wrong' if len(set(p[0])) != p[1] else None",
                })
                result = refutes(
                    self.client, "model", self.root / f"check-{index}.json", "image", GOAL,
                    [(["ONE", "one"], 2)], {0: [1]},
                )
                self.assertEqual(result, accepted)

    def test_citation_prefers_literal_quotes_and_never_strips_nested_markup(self):
        proof = {"finding": "Keep the literal string.", "requirement": '"unique words"'}
        goal = 'Print "unique words"'
        self.assertEqual(grounded_requirement(goal, proof), '"unique words"')
        self.assertEqual(grounded_requirement(GOAL, proof), "unique words")
        self.assertFalse(grounded_requirement(goal, proof | {"finding": ""}))
        for invalid in ('“"unique words"”', "‘unique’ ‘words’", '" "', '"unique words”'):
            self.assertFalse(grounded_requirement(GOAL, proof | {"requirement": invalid}))

    def test_repair_cannot_turn_into_a_task_training_on_a_disputed_grade(self):
        ctx = self.context(WEAK)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
        ]
        with self.assertRaisesRegex(Rejected, "active grader"):
            ctx.verify(
                Proposal("repair_evaluator", "check", (probe(["ONE", "one"], 2),))
            )

    def test_grader_cannot_change_if_locked(self):
        ctx = self.context(GOOD, MIXED, "tasks")
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
        ]
        with self.assertRaisesRegex(Rejected, "locked"):
            ctx.verify(Proposal("add_tasks", "investigate", (probe(["X", "x"], 2),)))

    def test_conflicting_reference_cannot_overwrite_private_answers(self):
        ctx = self.context(GOOD, MIXED, "evaluator")
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"case_0": "accept"}),
            receipt(
                {
                    "source": "def reference(data): return len({w.lower() if '-' in w else w for w in data})"
                }
            ),
        ]
        with self.assertRaisesRegex(Rejected, "verification"):
            ctx.verify(Proposal("repair_evaluator", "inspect", ()))

    def test_pair_can_reveal_a_program_bug_before_saturation(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["q","q","q"]'}),
        ]
        result = ctx.verify(
            Proposal("add_tasks", "cases", (probe(["x", "x", "x"], 1),))
        )
        self.assertEqual(result.suite.tasks[:-1], ctx.suite.tasks)
        self.assertEqual(result.evidence, "confirmed_program_gap")
        self.assertFalse(result.evaluator_changed)

    def test_real_calibrator_detects_a_regression_in_both_splits(self):
        ctx = self.context(GOOD)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"source": WEAK}),
            receipt({"case_0": '["PROTECTED","protected"]'}),
            receipt({"winner": "B", "reason": "Two distinct spellings."}),
        ]
        result = ctx.verify(
            Proposal("challenge_evaluation", "case", (probe(["a", "A"], 2),))
        )
        self.assertEqual(len(result.suite.tasks), 3)
        self.assertEqual(result.evidence, "confirmed_regression")
        for call in self.client.complete.call_args_list:
            self.assertNotIn("PROTECTED", call.args[0].prompt)
            self.assertNotIn("private", call.args[0].prompt)
        self.assertFalse((self.root / "program").exists())

    def test_a_comparison_that_cannot_detect_the_bug_is_discarded(self):
        ctx = self.context(WEAK)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["red","blue"]'}),
        ]
        with self.assertRaisesRegex(Rejected, "corroborating"):
            ctx.verify(Proposal("refine_tasks", "case", (probe(["a", "A"], 2),)))

    @staticmethod
    def batch(*obs):
        return SimpleNamespace(
            batch=SimpleNamespace(status=SimpleNamespace(value="policy_updated")),
            observations=obs,
        )

    def test_version_change_rescores_archive_and_restarts_only_the_new_scope(self):
        config = self.seed()
        old_run = []
        self.client.complete.side_effect = [
            finding(),
            plan("continue_program_rsi"),
            plan("add_tasks", probe(["a", "A"], 2)),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["X","x"]'}),
            finding(),
            plan("finish"),
            *confirmation_drafts(),
        ]

        def inner(cfg, *, run_id, batch_id, rounds):
            old_run.append(run_id)
            if batch_id != "batch-1":
                return self.batch()
            repo, snap, suite = evolution.load_snapshot(cfg)
            child = repo.commit(snap["revision"], WEAK, snap["measured_at"])
            folder = cfg.source_directory / "execution" / "candidate"
            folder.mkdir()
            row = {
                "suite_id": suite.suite_id,
                "child": child,
                "outcome": {"action_id": "candidate", "admission_fate": "admitted"},
                "development": checks.measure("image", WEAK, suite.development),
                "comparison": {child: checks.measure("image", WEAK, suite.validation)},
            }
            (folder / "measurements.json").write_text(json.dumps(row))
            return self.batch(
                SimpleNamespace(
                    action_id="candidate",
                    evidence_tier=SimpleNamespace(value="adaptive_b"),
                    effectiveness=SimpleNamespace(
                        label=SimpleNamespace(value="success")
                    ),
                    evaluation_validity=SimpleNamespace(value="valid"),
                )
            )

        with patch.object(evolution, "run_batch", side_effect=inner):
            report = evolution.evolve(
                config=config,
                output=self.root / "run",
                mode="both",
                batches=3,
                reviews=1,
            )
        self.assertNotEqual(old_run[0], old_run[1])
        self.assertEqual(report["batches"][0]["selected"], digest(WEAK))
        version = report["versions"][0]
        self.assertEqual(set(version["scores"]), {digest(PROGRAM), digest(WEAK)})
        self.assertEqual(version["scores"][digest(WEAK)]["development"], 2)
        self.assertEqual(report["decisions"][-1]["status"], "rejected")
        self.assertTrue(
            all(
                "private" not in call.args[0].prompt
                for call in self.client.complete.call_args_list
            )
        )
        self.assertEqual(
            Repository(config.parent / "program").git("status", "--porcelain"), ""
        )

    def test_rejected_proposal_never_changes_version_or_reveals_private_failure(self):
        config = self.seed(GOOD)
        self.client.complete.side_effect = [
            plan("add_tasks", probe(["x", "X"], 2)),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"source": WEAK}),
            receipt({"case_0": '["private"]'}),
            plan("continue_program_rsi"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config, output=self.root / "test", mode="both", batches=1
            )
        self.assertEqual(out["versions"], [])
        self.assertEqual(out["suite"], out["initial_suite"])
        self.assertNotIn("private", self.client.complete.call_args.args[0].prompt)

    def test_accounting_error_never_dispatches_another_call(self):
        config = self.seed()
        self.client.complete.return_value = receipt(
            {"action": "finish", "reason": "done", "probes": "[]"},
            raw_finish_reason="stop",
        )
        with (
            patch.object(
                evolution, "propose", side_effect=DispatchError("unknown cost")
            ),
            patch.object(evolution, "run_batch") as run,
            self.assertRaises(DispatchError),
        ):
            evolution.evolve(
                config=config, output=self.root / "job", mode="both", batches=1
            )
        run.assert_not_called()

    def test_finish_boundary_and_separate_outer_model(self):
        config = self.seed(GOOD)
        self.client.complete.side_effect = [
            plan("continue_program_rsi"),
            plan("finish"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()) as run:
            out = evolution.evolve(
                config=config,
                output=self.root / "stop",
                mode="both",
                outer_model="review-model",
                batches=4,
                rounds=2,
            )
        self.assertEqual(out["status"], "finished")
        self.assertEqual(out["outer_model"], "review-model")
        self.assertEqual(out["confirmation_model"], "review-model")
        self.assertEqual(out["program_model"], "model")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs["rounds"], 2)
        self.assertEqual(run.call_args.args[0].environment.settings["model"], "model")
        self.assertEqual(self.client.complete.call_args.args[0].model, "review-model")
        first, later = [
            json.loads(call.args[0].prompt)["allowed_actions"]
            for call in self.client.complete.call_args_list
        ]
        self.assertNotIn("finish", first)
        self.assertIn("finish", later)
        for call in self.client.complete.call_args_list:
            request = call.args[0]
            self.assertEqual(
                list(request.response_schema["properties"]["next_action"]["enum"]),
                json.loads(request.prompt)["allowed_actions"],
            )

    def test_fenced_independent_source_and_copied_public_pair(self):
        ctx = self.context(WEAK)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": "```python\n" + GOOD + "\n```"}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["A","a"]'}),
            receipt({"case_0": '["X","x"]'}),
        ]
        result = ctx.verify(Proposal("add_tasks", "case", (probe(["A", "a"], 2),)))
        self.assertEqual(result.evidence, "confirmed_program_gap")
        self.assertIn('["X","x"]', result.suite.tasks[-1].validation)

    def test_reject_changed_labels_if_confirmation_disagrees(self):
        ctx = self.context(GOOD, MIXED)
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"case_0": "accept"}),
            receipt({"source": FOLDED}),
            receipt({"source": FOLDED}),
        ]
        with self.assertRaisesRegex(Rejected, "confirmation"):
            ctx.verify(Proposal("repair_evaluator", "investigate", ()))

    def test_adjudication_gets_only_public_unlabeled_inputs(self):
        ctx = self.context(GOOD, MIXED)
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"case_0": "accept"}),
            receipt({"source": FOLDED}),
            receipt({"source": REFERENCE}),
            derivation(),
        ]
        revision = ctx.verify(
            Proposal("repair_evaluator", "do not share", (), "unique words")
        )
        self.assertEqual(revision.changed_answers, 2)
        last = json.loads(self.client.complete.call_args_list[-2].args[0].prompt)
        self.assertEqual(
            set(last), {"goal", "highlighted_clause", "unlabeled_inputs"}
        )
        self.assertEqual(last["unlabeled_inputs"], [["ONE", "one"]])
        self.assertEqual(last["highlighted_clause"], "unique words")

    def test_only_an_explicit_reproduced_retraction_can_release_a_global_hold(self):
        adapter = ADAPTER.replace('["empty", [], ["private"]]', '["other", ["a", "b"], ["private"]]')
        project = evolution.Project.read(self.seed(GOOD, adapter))
        valid = {
            "trust": "use", "requirement": "unique words",
            "finding": "I counted duplicates twice.", "case_0": "1", "case_1": "2",
        }
        for i, update in enumerate((
            {}, {"trust": "hold"}, {"case_1": "1"}, {"case_0": "wrong"},
            {"requirement": "repeated words"}, {"finding": ""}, {"case_1": None},
        )):
            folder = self.root / str(i)
            folder.mkdir()
            self.client.complete.side_effect = [
                plan("repair_evaluator", "case-000", "case-001", trust="hold"),
                receipt({"source": REFERENCE}), receipt({**valid, **update}),
            ]
            decision, revision = evolution._review(
                project, GOOD, self.client, "model", "both", folder, [], False, set(), {}
            )
            self.assertIsNone(revision)
            self.assertEqual(decision["status"], "rejected")
            self.assertEqual(decision["trust"], "hold" if update else "use")
            self.assertEqual("withdrawal" in decision, not update)
            prompt = json.loads(self.client.complete.call_args.args[0].prompt)
            self.assertEqual(set(prompt), {"goal", "concern", "cases", "independent_specification"})
            self.assertEqual(prompt["independent_specification"], REFERENCE)
            self.assertNotIn("private", str(prompt))

    def test_local_withdrawal_requires_every_disputed_input_and_an_exact_recalculation(self):
        adapter = ADAPTER.replace('["empty", [], ["private"]]', '["other", ["a", "b"], ["private"]]')
        project = evolution.Project.read(self.seed(GOOD, adapter))
        ids = ("case-000", "case-001")
        for i, (selected, source, clear) in enumerate((
            (ids, GOOD, True), (ids, "def solve(data): return 1", False),
            (ids, "def solve(data): return len(set(data)) if data else 9", False),
            (ids[:1], GOOD, True),
            (ids[:1], "def solve(data): return 1", False),
        )):
            folder = self.root / f"local-{i}"
            folder.mkdir()
            self.client.complete.side_effect = [
                plan("repair_evaluator", *selected, trust="hold " + ", ".join(ids)),
                receipt({"source": REFERENCE}),
                receipt({
                    "trust": "use" if selected == ids else "withdraw",
                    "requirement": "unique words",
                    "finding": "Duplicates count only once.", "source": source,
                }),
            ]
            decision, revision = evolution._review(
                project, GOOD, self.client, "model", "both", folder, [], False, set(), {}
            )
            self.assertIsNone(revision)
            self.assertEqual(decision["status"], "rejected")
            self.assertEqual(decision["trust"], "use" if clear else "hold")
            self.assertEqual(decision["disputed"], () if clear else ids)
            self.assertEqual(decision.get("prior_disputed"), ids if clear else None)
            prompt = json.loads(self.client.complete.call_args.args[0].prompt)
            self.assertEqual(set(prompt), {"goal", "concern", "inputs"})
            self.assertEqual(prompt["inputs"], [["one", "one"], ["a", "b"]])
            self.assertNotIn("private", str(prompt))

    def test_partial_execution_and_uncovered_disputes_cannot_trigger_retraction(self):
        for i, (disputed, code) in enumerate((
            ((), "def reference(x): return 1 / 0 if len(x) == 3 else len(set(x))"),
            (("case-000",), REFERENCE),
        )):
            ctx = self.context(GOOD)
            ctx.folder = self.root / str(i)
            ctx.folder.mkdir()
            draft = Proposal(
                "repair_evaluator", "disputed", (), "unique words",
                (("repeat", ["one", "one", "one"]),), "hold", disputed,
                explicit_global_hold=not disputed,
            )
            self.client.complete.return_value = receipt({"source": code})
            with self.assertRaises(Rejected):
                ctx.verify(draft)
            self.assertFalse(ctx.withdrawal)
            self.assertFalse((ctx.folder / "reconsider.json").exists())

    def test_quote_must_be_in_the_original_goal(self):
        self.client.complete.side_effect = [
            receipt(
                {
                    "trust": "hold",
                    "next_action": "repair_evaluator",
                    "requirement": "invent a new criterion",
                    "probes": "[]",
                    "diagnosis": "Check these targets.",
                }
            ),
            receipt({"quote": "made up"}),
        ]
        draft = propose(
            self.client,
            "model",
            self.root,
            mode="both",
            goal=GOAL,
            contract="json",
            source=GOOD,
            development={},
            history=[],
        )
        self.assertEqual(draft.requirement, "")

    def test_noncontiguous_citation_can_only_highlight_an_original_passage(self):
        citation = "Count ... words"
        self.client.complete.side_effect = [
            receipt(
                {
                    "trust": "hold",
                    "next_action": "repair_evaluator",
                    "requirement": citation,
                    "probes": "[]",
                    "diagnosis": "check",
                }
            ),
            receipt({"quote": "unique words"}),
        ]
        draft = propose(
            self.client,
            "model",
            self.root,
            mode="both",
            goal=GOAL,
            contract="json",
            source=GOOD,
            development={},
            history=[],
        )
        self.assertEqual(draft.requirement, "unique words")
        self.assertEqual(
            json.loads(self.client.complete.call_args.args[0].prompt),
            {"goal": GOAL, "citation": citation},
        )

    def test_different_environment_not_loaded_by_research(self):
        config = self.seed()
        config.write_text(
            config.read_text().replace(
                "agentpilot.project.environment:create_dependencies",
                "other.adapter:make",
            )
        )
        with (
            patch.object(evolution, "run_batch") as run,
            self.assertRaisesRegex(ValueError, "prepared Python"),
        ):
            evolution.evolve(config=config, output=self.root / "other", batches=2)
        run.assert_not_called()
        self.provider.assert_not_called()
        self.assertFalse((self.root / "other").exists())

    def test_follow_up_is_executed_blindly_and_repair_does_not_copy_forecast(self):
        config = self.seed(WEAK, MIXED)
        self.experiment.side_effect = investigate
        self.client.complete.side_effect = [
            experiment(probe(["a", "A"], 99)),
            receipt({"source": REFERENCE}),
            finding(probe(["toy", "TOY"], 77)),
            plan("repair_evaluator", "trial_1", trust="hold"),
            receipt({"case_0": "accept"}),
            receipt(COMPATIBLE),
            receipt({"source": REFERENCE}),
            receipt({"case_0": '["a","A"]'}),
            receipt({"case_0": '["fresh","FRESH"]'}),
            derivation(),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config,
                output=self.root / "resolved",
                mode="both",
                batches=1,
                reviews=1,
            )
        (decision,) = out["decisions"]
        self.assertEqual(decision["follow_up"], 1)
        self.assertEqual(decision["shared_errors"], 2)
        self.assertEqual(out["batches"][0]["trust"], "use")
        prompts = [
            json.loads(call.args[0].prompt)
            for call in self.client.complete.call_args_list
        ]
        self.assertEqual(set(prompts[2]), {"goal", "conflicts"})
        self.assertEqual(
            set(prompts[2]["conflicts"]["trial_0"]), {"input", "alternatives"}
        )
        self.assertNotIn("private", json.dumps(prompts))
        self.assertNotIn("FRESH", json.dumps(prompts))
        observations = prompts[3]["experiment"]
        self.assertEqual(observations["follow_up"], ["trial_1"])
        self.assertEqual(
            observations["trials"]["trial_0"]["prediction"]["expected"], 99
        )
        row = observations["trials"]["trial_1"]
        self.assertEqual(row["grader"], row["program"])
        self.assertEqual(row["simulation"], {"answer": 2})
        self.assertEqual(prompts[4]["checks"]["case_0"]["expected"], 2)

    def test_conflict_probe_cannot_expose_a_private_input(self):
        config = self.seed(PROGRAM)
        self.client.complete.side_effect = [
            finding(probe(["private"], 99)),
            plan("continue_program_rsi"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config, output=self.root / "safe", mode="both", batches=1
            )
        self.assertEqual(out["decisions"][0]["trials"], 0)
        request = self.client.complete.call_args.args[0]
        self.assertNotIn("private", request.prompt)
        self.assertNotIn("99", request.prompt)

    def test_shared_error_triggers_blind_simulation_despite_unanimous_prediction(self):
        project = evolution.Project.read(self.seed(WEAK, MIXED))
        context = self.context(WEAK, MIXED)
        check = (
            "def violation(pair):\n"
            "    words, total = pair\n"
            "    if len(words)==2 and words[0]!=words[1] and total!=2:\n"
            "        return 'distinct strings collapsed'"
        )
        self.client.complete.side_effect = [
            experiment(probe(["Aa", "aa"], 1), invariant=check),
            receipt({"source": REFERENCE}),
        ]
        dev = checks.measure("image", WEAK, project.suite.development)
        observed = investigate(self.client, "model", self.root, project, WEAK, dev, [])
        self.assertTrue(all(row["passed"] for row in dev.values()))
        self.assertEqual(set(observed["violations"]), {"trial_0", "case-000"})
        for issues in observed["violations"].values():
            self.assertEqual(set(issues), {"grader", "program"})
            self.assertEqual(issues["grader"], issues["program"])
        context.simulate(observed)
        trial = observed["trials"]["trial_0"]
        self.assertEqual(trial["program"], trial["grader"])
        self.assertEqual(trial["grader"], {"answer": 1})
        self.assertEqual(trial["simulation"], {"answer": 2})
        blind = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(blind, {
            "goal": GOAL, "highlighted_clause": "unique words",
            "unlabeled_inputs": [["Aa", "aa"]],
        })
        self.assertEqual(context.binding, MIXED)

    def test_requested_blind_check_can_challenge_shared_public_answer_without_trials(self):
        project = evolution.Project.read(self.seed(WEAK, MIXED))
        self.client.complete.side_effect = [
            experiment(simulate="yes"), receipt({"source": REFERENCE}), finding(),
        ]
        ctx = self.context(WEAK, MIXED)
        dev = checks.measure("image", WEAK, project.suite.development)
        report = investigate(self.client, "model", self.root, project, WEAK, dev, [])
        ctx.simulate(report, explore=True, development=dev)
        self.assertEqual(report["development_simulation"], {"case-000": {"answer": 2}})
        self.assertEqual(report["trials"], {})
        self.assertTrue(dev["case-000"]["passed"])
        evolution.reconcile(self.client, "model", self.root, project, WEAK, dev, report)
        blind, review = [
            json.loads(call.args[0].prompt) for call in self.client.complete.call_args_list[-2:]
        ]
        self.assertNotIn("private", str([blind, review]))
        self.assertEqual(set(blind), {"goal", "highlighted_clause", "unlabeled_inputs"})
        self.assertEqual(review["conflicts"], {
            "case-000": {"input": ["ONE", "one"], "alternatives": [{"answer": 1}, {"answer": 2}]}
        })

    def test_blind_coverage_can_find_shared_error_without_a_hand_prediction(self):
        project = evolution.Project.read(self.seed(WEAK, MIXED))
        self.client.complete.side_effect = [
            receipt({"source": "def generate(seed): return ['case', ['Ab', 'ab']]"}),
            receipt(COMPATIBLE),
            receipt({"source": REFERENCE}),
            finding(probe(["BLUE", "blue"], 2)),
            plan("repair_evaluator", "trial_0"),
        ]
        examples = coverage.explore(self.client, "model", self.root / "draws", project)
        self.assertEqual(examples, (("case", ["Ab", "ab"]),))
        ctx = self.context(WEAK, MIXED)
        ctx.coverage = examples
        report = {}
        ctx.simulate(report, explore=True)
        self.assertEqual(report["coverage_trials"], ["trial_0"])
        row = report["trials"]["trial_0"]
        self.assertEqual(row["program"], row["grader"])
        self.assertEqual(row["simulation"], {"answer": 2})
        self.assertNotIn("expected", row["prediction"])
        evolution.reconcile(self.client, "model", self.root, project, WEAK, {}, report)
        self.assertEqual(report["contradictions"], [])
        proposal = propose(
            self.client, "model", self.root, mode="both", goal=GOAL, contract=ctx.contract,
            source=WEAK, development={}, history=[], experiment=report,
        )
        self.assertEqual(proposal.audit, examples)
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual(set(prompts[0]), {"goal", "public_inputs"})
        self.assertEqual(prompts[1], {"goal": GOAL, "proposed_inputs": [["Ab", "ab"]]})
        self.assertEqual(prompts[2]["unlabeled_inputs"], [["Ab", "ab"]])
        self.assertNotIn("private", str(prompts))
        differences = prompts[-1]["observed_differences"]
        self.assertEqual(differences["simulation_trials"], ["trial_0"])
        self.assertEqual(differences["shared_answer_conflicts"], ["trial_0"])
        self.assertNotIn("trial_0", differences.get("prediction_trials", []))

    def test_invariant_challenges_unanimous_sweep_without_disclosing_its_origin(self):
        project = evolution.Project.read(self.seed(WEAK, MIXED))
        dev = checks.measure("image", WEAK, project.suite.development)
        ctx = self.context(WEAK, MIXED)
        ctx.coverage = (("case", ["Ab", "ab"]), ("repeat", ["b", "b"]))
        invariant = (
            "def violation(pair):\n"
            "    xs, n = pair\n"
            "    if all(len(x) == 2 for x in xs) and len(set(xs)) > n:\n"
            "        return 'distinct spelling missing'"
        )
        self.client.complete.side_effect = [
            experiment(invariant=invariant), receipt({"source": FOLDED}),
            finding(probe(["B", "b"], 2)), plan("repair_evaluator", "trial_0"),
        ]
        report = investigate(self.client, "model", self.root, project, WEAK, dev, [])
        self.assertFalse(report["violations"])
        ctx.simulate(report, explore=True, development=dev)
        self.assertEqual(report["coverage_trials"], ["trial_0"])
        self.assertEqual(set(report["violations"]["trial_0"]), {"program", "grader", "simulation"})
        evolution.reconcile(self.client, "model", self.root, project, WEAK, dev, report)
        self.assertEqual(report["follow_up"], ["trial_1"])
        proposal = propose(
            self.client, "model", self.root, mode="both", goal=GOAL, contract=ctx.contract,
            source=WEAK, development=dev, history=[], experiment=report,
        )
        self.assertEqual(proposal.audit, ctx.coverage[:1])
        blind, review = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list[1:3]]
        self.assertNotIn("distinct spelling missing", str([blind, review]))
        self.assertEqual(review["conflicts"], {
            "trial_0": {"input": ["Ab", "ab"], "alternatives": [{"answer": 1}]}
        })

    def test_bad_sweep_diagnostic_does_not_hide_contrasts_or_flag_agreements(self):
        examples = (("equal", ["a", "a"]), ("different", ["Ab", "ab"]))
        for code in (
            "def violation(pair): return 1 / 0",
            "def violation(pair, seen=[]): seen.append(1); return str(len(seen))",
        ):
            report = {"invariant": code}
            coverage.compare("image", examples, WEAK, MIXED, REFERENCE, report)
            self.assertNotIn("violations", report)
            self.assertEqual(report["coverage_trials"], ["trial_0"])
            self.assertEqual(report["trials"]["trial_0"]["prediction"]["dimension"], "different")

    def test_sweep_preserves_other_gaps_when_simulation_conflicts_dominate(self):
        examples = tuple((str(i), [str(i)]) for i in range(9)) + (("gap", ["Ab", "ab"]),)
        code = "def reference(data): return 2"
        report = {}
        coverage.compare("image", examples, WEAK, ADAPTER, code, report)
        self.assertEqual(len(report["coverage_trials"]), 6)
        self.assertIn("gap", [r["prediction"]["dimension"] for r in report["trials"].values()])

    def test_only_memory_summary_calls_use_the_frozen_format_guidance(self):
        from agentpilot.policy.memory import MEMORY_SUMMARY_CONTRACT
        from agentpilot.project.models import ProjectCompletions
        from agentpilot.providers import CompletionRequest

        client = Mock(provider_name="openrouter")
        bound = ProjectCompletions(client, "Frozen guidance.")
        for contract in (MEMORY_SUMMARY_CONTRACT, "other"):
            req = CompletionRequest(
                model="model", disable_reasoning=True, prompt="Unchanged input", system="Policy",
                metadata={"contract": contract}, response_schema={"type": "object"},
            )
            self.assertIs(bound.complete(req), client.complete.return_value)
            sent = client.complete.call_args.args[0]
            if contract == MEMORY_SUMMARY_CONTRACT:
                self.assertEqual(sent.system, "Policy\n\nFrozen guidance.")
                self.assertEqual(sent.prompt, req.prompt)
                self.assertEqual(sent.response_schema, req.response_schema)
                self.assertEqual(req.system, "Policy")
            else:
                self.assertIs(sent, req)

    def test_unscored_examples_are_public_compact_and_scoped_to_generated_evolution(self):
        seed = evolution.Project.read(self.seed())
        examples = (
            ("private", ["private"]), ("control", ["x", "x"]),
            ("scored", ["one", "one"]), ("large", ["z" * 4096]),
            ("first", ["a", "b"]), ("first", ["c"]), ("second", ["d"]),
        )
        for origin, active in (("supplied", True), ("generated", False), ("generated", True)):
            seed.snapshot["evaluation_origin"] = origin
            trial = seed.fork(
                self.root / f"{origin}-{active}", seed.source, seed.binding,
                seed.suite, screen_feedback=active, coverage=examples,
            )
            if active and origin == "generated":
                self.assertEqual(trial.snapshot["unscored_inputs"], [["c"], ["d"]])
                self.assertTrue(trial.snapshot["summary_guidance"])
            else:
                self.assertNotIn("unscored_inputs", trial.snapshot)
                self.assertNotIn("summary_guidance", trial.snapshot)
            self.assertEqual(trial.snapshot["baseline"], seed.snapshot["baseline"])
            self.assertEqual(trial.suite, seed.suite)

    def test_freezing_a_repaired_grader_preserves_the_binding_but_retires_its_description(self):
        seed = evolution.Project.read(self.seed())
        for origin in ("supplied", "generated"):
            seed.snapshot["evaluation_origin"] = origin
            corrected = seed.fork(
                self.root / origin, seed.source, seed.binding, seed.suite,
                screen_feedback=True, repaired=True,
            )
            later = corrected.fork(
                self.root / (origin + "-later"), seed.source, seed.binding, seed.suite
            )
            for project in (corrected, later):
                self.assertEqual(project.binding, seed.binding)
                self.assertEqual(project.snapshot["contract"], seed.snapshot["contract"])
                self.assertEqual(bool(project.snapshot.get("repaired_evaluator")), origin == "generated")
        context = self.context()
        context.repaired = True
        self.assertEqual(context.public, {"goal": GOAL})

    def test_coverage_suppresses_the_entire_batch_on_collision_without_feedback(self):
        project = evolution.Project.read(self.seed())
        for i, value in enumerate((["private"], ["x", "x"])):
            self.client.complete.return_value = receipt({
                "source": f"def generate(seed): return ['one', {value!r} if seed else ['new']]"
            })
            path = self.root / str(i)
            self.assertEqual(coverage.explore(self.client, "model", path, project), ())
            self.assertFalse((path / "inputs.json").exists())
        self.assertEqual(self.client.complete.call_count, 2)

    def test_blind_coverage_excludes_cited_violations_and_propagates_dispatch_failures(self):
        project = evolution.Project.read(self.seed())
        self.client.complete.side_effect = [
            receipt({"source": "def generate(seed): return ['one', 4 if seed else ['new']]"}),
            receipt(COMPATIBLE),
            DispatchError("pending"),
        ]
        examples = coverage.explore(self.client, "model", self.root / "draws", project)
        self.assertEqual(examples, (("one", ["new"]),))
        with self.assertRaises(DispatchError):
            coverage.explore(self.client, "model", self.root / "other", project)

    def test_coverage_repairs_a_crashing_checker_without_redrawing_the_inputs(self):
        project = evolution.Project.read(self.seed())
        self.client.complete.side_effect = [
            receipt({"source": "def generate(seed): return 'size', ['new'] * (1 + seed % 2)"}),
            receipt({
                **COMPATIBLE,
                "input_check": "import json\ndef violation(data): return json.loads(data)",
            }),
            receipt({"preconditions": "", "input_check": COMPATIBLE["input_check"]}),
        ]
        folder = self.root / "draws"
        examples = coverage.explore(self.client, "model", folder, project)
        self.assertEqual(examples, (("size", ["new"]), ("size", ["new", "new"])))
        self.assertEqual(self.client.complete.call_count, 3)
        self.assertEqual(json.loads(self.client.complete.call_args.args[0].prompt), {"goal": GOAL})
        self.assertTrue((folder / "input-repair.json").exists())
        self.assertFalse((folder / "coverage-1.json").exists())

    def test_coverage_can_repair_a_wrong_envelope_but_not_a_protected_collision(self):
        project = evolution.Project.read(self.seed())
        for index, value in enumerate((["fresh"], ["private"])):
            self.client.reset_mock()
            self.client.complete.side_effect = [
                receipt({"source": "def generate(seed): return 'one', {'data': ['wrong']}"}),
                receipt(COMPATIBLE),
                receipt({"source": f"def generate(seed): return 'one', {value!r}"}),
            ]
            path = self.root / str(index)
            cases = coverage.explore(self.client, "model", path, project)
            self.assertEqual(cases, (("one", value),) if not index else ())
            self.assertEqual(self.client.complete.call_count, 3)
            check, retry = [
                json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list[1:]
            ]
            self.assertEqual(check, {"goal": GOAL, "proposed_inputs": [{"data": ["wrong"]}]})
            self.assertIn("array", retry["preparation_error"])
            self.assertNotIn("private", str([check, retry]))
            self.assertEqual((path / "inputs.json").exists(), not index)

    def test_local_repair_must_reproduce_the_rest_of_the_coverage_experiment(self):
        ctx = self.context()
        ctx.coverage = (("case", ["Red", "red"]),)
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}), receipt({"source": REFERENCE}),
        ]
        first, check = ctx.confirm_repair(
            FOLDED, "unique words", [["x", "x"]], [{"answer": 1}]
        )
        self.assertEqual(first, REFERENCE)
        self.assertEqual(check, REFERENCE)
        final_call = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(final_call["unlabeled_inputs"], [["x", "x"], ["Red", "red"]])
        self.assertNotIn("contract", final_call)
        self.assertNotIn("expected", final_call)
        self.assertNotIn(FOLDED, str(final_call))

    def test_coverage_disagreement_on_unselected_inputs_can_block_a_repair(self):
        ctx = self.context()
        ctx.coverage = (("case", ["Red", "red"]),)
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"source": REFERENCE + " if len(set(data)) < 2 else 3"}),
        ]
        with self.assertRaisesRegex(Rejected, "confirmation"):
            ctx.confirm_repair(FOLDED, "unique words", [["x", "x"]], [{"answer": 1}])
        self.assertEqual(ctx.unresolved, {"input": ["Red", "red"], "alternatives": [1, 2, 3]})
        project = evolution.Project.read(self.seed())
        history = [{"status": "rejected", "unresolved": ctx.unresolved, "unrelated": "private"}]
        self.client.complete.side_effect = [experiment()]
        investigate(self.client, "model", self.root, project, PROGRAM, {}, history)
        prompt = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(prompt["previous_diagnoses"], [
            {"status": "rejected", "unresolved": ctx.unresolved}
        ])
        self.assertNotIn("private", str(prompt))

    def test_failed_prediction_still_locates_an_unlabeled_coverage_contrast(self):
        ctx = self.context()
        ctx.coverage = tuple(("example", [str(i)]) for i in range(5)) + (
            ("other", ["Red", "red"]),
        )
        self.client.complete.side_effect = [
            receipt({"source": FOLDED}), receipt({"source": REFERENCE}),
        ]
        self.assertEqual(ctx.confirm_repair(
            REFERENCE, "unique words", [["X", "x"]], [{"answer": 2}]
        ), (REFERENCE, REFERENCE))
        question = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(question, {
            "goal": GOAL, "highlighted_clause": "unique words",
            "unlabeled_inputs": [["X", "x"], ["Red", "red"]],
        })

    def test_repair_disagreements_cannot_disclose_protected_examples_or_vote_counts(self):
        ctx = self.context()
        values = [["x", "x"], ["private"], ["one", "two", "three"]]
        rows = [
            [{"answer": n}, {"answer": n}, {"answer": n}] for n in (1, 1, 2)
        ]
        rows.append([{"error": "sensitive"}] * 3)
        protected = checks.protected_inputs(ctx.suite, ctx.controls)
        self.assertEqual(
            coverage.anonymous_contrast(values, rows, protected),
            {"input": values[-1], "alternatives": [1, 2]},
        )
        for value in values[:2]:
            with self.assertRaisesRegex(Rejected, "unavailable"):
                ctx.verify(Proposal("add_tasks", "test", (probe(value, 1),)))
        self.client.complete.assert_not_called()

    def test_proposer_can_request_blind_execution_without_requiring_a_violation(self):
        project = evolution.Project.read(self.seed(WEAK, MIXED))
        context = self.context(WEAK, MIXED)
        self.client.complete.side_effect = [
            experiment(probe(["X", "x"], 1), simulate="yes"),
            receipt({"source": REFERENCE}),
        ]
        observed = investigate(self.client, "model", self.root, project, WEAK, {}, [])
        self.assertTrue(observed["simulate"])
        self.assertNotIn("violations", observed)
        context.simulate(observed)
        context.simulate(observed)
        self.assertEqual(self.client.complete.call_count, 2)
        self.assertEqual(observed["trials"]["trial_0"]["simulation"], {"answer": 2})

    def test_failed_or_absent_diagnostic_cannot_fabricate_a_disagreement(self):
        project = evolution.Project.read(self.seed(GOOD))
        for i, check in enumerate(["", "def violation(pair): return 1/0"]):
            folder = self.root / str(i)
            folder.mkdir()
            self.client.complete.return_value = experiment(probe(["b"], 1), invariant=check)
            observed = investigate(self.client, "model", folder, project, GOOD, {}, [])
            self.assertNotIn("violations", observed)
            self.context(GOOD).simulate(observed)
            self.assertEqual(observed["trials"]["trial_0"]["program"], {"answer": 1})
            self.assertEqual((folder / "invariant-error.json").exists(), bool(check))
        self.assertEqual(self.client.complete.call_count, 2)

    def test_failed_simulation_is_not_dispatched_again_for_follow_up_inputs(self):
        config = self.seed(GOOD)
        self.experiment.side_effect = investigate
        self.client.complete.side_effect = [
            experiment(probe(["a", "A"], 0)),
            *[receipt({"source": "def reference(data): return len(data)"}) for _ in range(3)],
            finding(probe(["red", "RED"], 0)),
            plan("continue_program_rsi"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config, output=self.root / "retry", mode="both", batches=1
            )
        self.assertEqual(self.client.complete.call_count, 6)
        for call in self.client.complete.call_args_list[2:4]:
            retry = json.loads(call.args[0].prompt)
            self.assertIn("failed a control", retry["preparation_error"])
            self.assertNotIn("Known output", retry["preparation_error"])
        self.assertEqual(out["decisions"][0]["status"], "continue")
        self.assertEqual(out["decisions"][0]["follow_up"], 1)
        trial = json.loads(self.client.complete.call_args.args[0].prompt)["experiment"][
            "trials"
        ]["trial_1"]
        self.assertNotIn("simulation", trial)
        self.assertEqual(trial["program"], {"answer": 2})

    def test_disputed_ranking_keeps_incumbent_then_reconsiders_admitted_program(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(),
            plan("continue_program_rsi", trust="hold"),
            finding(),
            plan("continue_program_rsi"),
            *confirmation_drafts(),
        ]

        def run(project, batch_id, rounds, archive, scores):
            if batch_id == "batch-1":
                archive[digest(GOOD)] = GOOD
                scores[digest(GOOD)] = {"development": 2, "comparison": 2}
            return {"status": "policy_updated"}, []

        with patch.object(evolution, "_execute", side_effect=run) as inner:
            out = evolution.evolve(
                config=config, output=self.root / "guarded", mode="both", batches=2
            )
        self.assertEqual(inner.call_count, 2)
        first, last = out["batches"]
        self.assertEqual(first["selected"], digest(PROGRAM))
        self.assertEqual(first["selection"]["outcome"], "held")
        self.assertIn(digest(GOOD), first["scores"])
        self.assertEqual(last["selection"]["outcome"], "provisional")
        self.assertEqual(out["confirmation"]["outcome"], "confirmed")
        self.assertTrue(evolution.Project.read(out["config"]).snapshot["screen_feedback"])
        self.assertEqual(Path(out["program"]).read_text(), GOOD)
        prompts = [
            json.loads(call.args[0].prompt)
            for call in self.client.complete.call_args_list
        ]
        self.assertEqual(prompts[3]["history"][0]["trust"], "hold")
        self.assertEqual(len(prompts), 8)
        self.assertEqual(set(prompts[-3]), {"goal", "contract"})
        self.assertEqual(prompts[-3], prompts[-2])
        self.assertEqual(prompts[-4], {"goal": GOAL})
        self.assertEqual(prompts[-1]["unlabeled_inputs"], [["one", "one"], []])
        self.assertNotIn("private", json.dumps(prompts))
        self.assertNotIn(digest(GOOD), json.dumps(prompts))

    def test_only_the_latest_trusted_admitted_tie_can_challenge_the_seed(self):
        scores = {
            k: {"development": 3, "comparison": 3}
            for k in ("start", "earlier", "later", "disputed", "not_requested")
        }
        scores["weaker"] = {"development": 2, "comparison": 3}
        decisions = [
            {"compared_program": k, "trust": "use"}
            for k in ("earlier", "later", "weaker", "rejected")
        ]
        decisions.append({"compared_program": "disputed", "trust": "hold"})
        selection = evolution.Selection(trust="use")
        self.assertEqual(selection.challenger("start", "start", scores, decisions), "later")
        self.assertEqual(selection.challenger("start", "leader", scores, decisions), "leader")
        self.assertEqual(selection.challenger("start", "start", scores, []), "start")
        for locked in (evolution.Selection(), evolution.Selection(fixed=True, trust="use")):
            self.assertEqual(locked.challenger("start", "start", scores, decisions), "start")

    def test_tie_needs_terminal_evidence_and_never_rewrites_the_batch(self):
        config = self.seed(WEAK)
        decision = {
            "status": "continue",
            "trust": "use",
            "compared_program": digest(GOOD),
        }

        def run(project, batch_id, rounds, archive, scores):
            archive[digest(GOOD)] = GOOD
            scores[digest(GOOD)] = {"development": 2, "comparison": 2}
            return {"status": "policy_updated"}, []

        self.client.complete.side_effect = [
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return ['FR', 'fr', str(seed)]"}),
            receipt({"source": "def generate(seed): return ['NX', 'nx', str(seed)]"}),
            receipt({"source": REFERENCE}),
        ]
        with (
            patch.object(evolution, "_execute", side_effect=run),
            patch.object(evolution, "_review", return_value=(decision, None)),
        ):
            out = evolution.evolve(
                config=config, output=self.root / "nomination", mode="both", batches=1
            )
        self.assertEqual(out["nomination"], "proposer_comparison_on_tie")
        self.assertEqual(out["batches"][0]["selected"], digest(WEAK))
        self.assertEqual(out["candidate"], digest(GOOD))
        self.assertEqual(out["confirmation"]["outcome"], "confirmed")
        self.assertEqual(Path(out["program"]).read_text(), GOOD)
        self.assertEqual(self.client.complete.call_count, 4)

    def test_inconclusive_edit_only_gets_the_unused_terminal_test(self):
        config = self.seed(PROGRAM)
        candidate = Alternative(GOOD, "earlier", True)
        decisions = [
            ({"status": "continue", "trust": "use"}, None),
            ({
                "status": "continue", "trust": "use", "compared": "candidate_0",
                "compared_program": digest(GOOD),
            }, None),
        ]
        self.client.complete.side_effect = confirmation_drafts()
        with (
            patch.object(evolution, "run_batch", return_value=self.batch()),
            patch.object(evolution, "alternatives", return_value={"candidate_0": candidate}),
            patch.object(evolution, "_review", side_effect=decisions),
        ):
            out = evolution.evolve(
                config=config, output=self.root / "reserve", mode="both", batches=2
            )
        self.assertEqual(out["nomination"], "proposer_comparison_on_inconclusive_gain")
        self.assertEqual(out["nominated_action"], "earlier")
        self.assertEqual(out["candidate"], digest(GOOD))
        self.assertEqual(out["confirmation"]["outcome"], "confirmed")
        self.assertEqual(Path(out["program"]).read_text(), GOOD)
        self.assertEqual(self.client.complete.call_count, 4)
        for batch in out["batches"]:
            self.assertEqual(batch["selected"], digest(PROGRAM))
            self.assertNotIn(digest(GOOD), batch["scores"])

    def test_terminal_screen_cannot_revive_a_disputed_or_obsolete_nomination(self):
        ctx = self.context()
        selection = evolution.Selection()
        edit = Alternative(GOOD, "previous", True)
        decision = {"trust": "use", "compared_program": digest(GOOD)}
        for change, revision in [
            ({"trust": "hold"}, None),
            ({"trust": "hold", "disputed": ("case-000",)}, None),
            (decision, SimpleNamespace(evaluator_changed=False)),
        ]:
            selection.update(decision, ctx.suite, None, edit)
            self.assertEqual(selection.pending, edit)
            selection.update(change, ctx.suite, revision)
            self.assertIsNone(selection.pending)
        selection.update(decision, ctx.suite, None, Alternative(WEAK, "different", True))
        self.assertIsNone(selection.pending)

    def test_verified_repair_can_reopen_a_negative_edit_only_for_the_final_test(self):
        config = self.seed(WEAK, MIXED)
        binding = MIXED.replace("len({v.lower() for v in data})", "len(set(data))")
        suite = self.context(GOOD, binding).suite
        revision = Revision(binding, suite, 2, True, "confirmed_reference_error", 1)
        edit = Alternative(GOOD, "penalized", False, ("case-001",), valid_rejection=True)
        reviews = [
            ({"status": "continue", "trust": "hold"}, None),
            ({"status": "accepted", "trust": "hold", "disputed": ("case-000",),
              "compared": "candidate_0", "compared_program": digest(GOOD)}, revision),
        ]
        with (
            patch.object(evolution, "run_batch", return_value=self.batch()),
            patch.object(evolution, "alternatives", return_value={"candidate_0": edit}),
            patch.object(evolution, "_review", side_effect=reviews),
            patch.object(evolution, "confirm", return_value={"outcome": "held"}) as confirm,
        ):
            out = evolution.evolve(
                config=config, output=self.root / "repaired", mode="both", batches=2
            )
        confirm.assert_called_once()
        self.assertEqual(out["nomination"], "proposer_comparison_after_correction")
        self.assertEqual(out["nominated_action"], "penalized")
        self.assertNotIn(digest(GOOD), out["versions"][0]["scores"])
        self.assertNotIn(digest(GOOD), out["batches"][-1]["scores"])
        self.assertEqual(out["candidate"], digest(GOOD))
        self.assertEqual(Path(out["program"]).read_text(), WEAK)

    def test_corrected_nomination_needs_a_verified_public_reversal_and_private_gain(self):
        ctx = self.context(WEAK, MIXED)
        binding = MIXED.replace("len({v.lower() for v in data})", "len(set(data))")
        suite = self.context(GOOD, binding).suite
        revision = Revision(binding, suite, 2, True, "confirmed_reference_error", 1)
        decision = {"trust": "use", "compared_program": digest(GOOD)}
        edit = Alternative(GOOD, "rejected", False, valid_rejection=True)
        selection = evolution.Selection()
        for change, rev, candidate in (
            ({"disputed": ("case-001",)}, revision, edit),
            ({"compared_program": digest(PROGRAM)}, revision, edit),
            ({}, revision, Alternative(GOOD, "invalid", False)),
            ({}, revision, Alternative(GOOD, "passed", False, ("case-000",), True)),
            ({}, Revision(binding, suite, 0, False, "confirmed_program_gap"), edit),
            ({}, revision, None),
        ):
            selection.update(decision | change, ctx.suite, rev, candidate)
            self.assertIsNone(selection.pending)
        selection.update(decision, ctx.suite, revision, edit)
        self.assertEqual(selection.pending_scores("image", suite, WEAK, {}), {
            "development": 2, "comparison": 2,
        })
        for data in ('["ONE", "one"]', '["private-b", "private-B"]', '[]'):
            # Lose the corrected gain, the private gain or an unrelated success.
            code = f"def solve(data): return 1 if data == {data} else len(set(data))"
            selection.update(
                decision | {"compared_program": digest(code)}, ctx.suite, revision,
                Alternative(code, "flawed", False, valid_rejection=True),
            )
            self.assertIsNone(selection.pending_scores("image", suite, WEAK, {}))
        selection.update(decision, ctx.suite, revision, edit)
        selection.update({"trust": "hold"}, suite, None)
        self.assertIsNone(selection.pending)
        self.assertEqual(selection.corrected, ())

    def test_last_batch_can_use_only_the_one_unused_terminal_test(self):
        config = self.seed(PROGRAM)
        candidate = Alternative(GOOD, "final", True, ("case-000", "case-001"))
        record = {"status": "policy_updated", "actions": [{"id": "final", "admission": "rejected"}]}
        self.client.complete.side_effect = confirmation_drafts()
        with (
            patch.object(evolution, "_execute", return_value=(record, [])),
            patch.object(evolution, "alternatives", return_value={"candidate_0": candidate}),
            patch.object(evolution, "_review", return_value=({"trust": "use", "status": "continue"}, None)),
        ):
            out = evolution.evolve(
                config=config, output=self.root / "last", mode="both", batches=1
            )
        self.assertEqual(out["nomination"], "final_batch_inconclusive_gain")
        self.assertEqual(out["nominated_action"], "final")
        self.assertEqual(out["confirmation"]["outcome"], "confirmed")
        self.assertEqual(out["selected"], digest(GOOD))
        self.assertEqual(record["selected"], digest(PROGRAM))
        self.assertNotIn(digest(GOOD), record["scores"])
        self.assertEqual(record["actions"][0]["admission"], "rejected")
        self.assertEqual(self.client.complete.call_count, 4)

    def test_terminal_nomination_cannot_shop_for_private_gains_or_override_a_hold(self):
        record = {"status": "policy_updated", "actions": [{"id": "final"}]}
        scores = {"base": {"development": 1}}
        first = Alternative(GOOD, "first", False, ("a", "b"))
        later = Alternative(WEAK, "later", True, ("a", "b"))
        for selection in (
            evolution.Selection(fixed=True), evolution.Selection(trust="hold"),
            evolution.Selection(trust="use", disputed=("case-000",)),
            evolution.Selection(trust="use", pending=first),
        ):
            with patch.object(evolution, "alternatives") as choices:
                selection.nominate_last(None, record, "base", scores)
                choices.assert_not_called()
        selection = evolution.Selection(trust="use")
        with patch.object(evolution, "alternatives", return_value={"a": first, "b": later}):
            selection.nominate_last(None, record, "base", scores)
        self.assertIsNone(selection.pending)

    def test_final_public_gain_precedes_a_tie_without_a_second_private_screen(self):
        start, tie = digest(PROGRAM), digest(WEAK)
        scores = {key: {"development": 1, "comparison": 1} for key in (start, tie)}
        decisions = [{"trust": "use", "compared_program": tie}]
        record = {"status": "policy_updated", "actions": [{"id": "final"}]}
        tied = Alternative(WEAK, "prior", False, ("case-000",))
        for eligible in (True, False):
            selection = evolution.Selection(trust="use", pending=tied)
            self.assertEqual(selection.challenger(start, start, scores, decisions), tie)
            final = Alternative(GOOD, "final", eligible, ("case-000", "case-001"))
            with patch.object(evolution, "alternatives", return_value={"candidate_0": final}):
                selection.nominate_last(None, record, start, scores)
            self.assertTrue(selection.last_batch)
            self.assertIs(selection.pending, final if eligible else None)
            self.assertEqual(selection.challenger(start, start, scores, decisions), start)
            with patch.object(evolution, "measure", side_effect=ExecutionFailure("failed")):
                self.assertIsNone(selection.pending_scores("image", self.context().suite, PROGRAM, scores))
            self.assertEqual(selection.challenger(start, start, scores, decisions), start)

    def test_terminal_screen_requires_an_unadmitted_gain_without_any_lost_case(self):
        ctx = self.context()
        loses_one = "def solve(data): return -1 if not data else len(set(data))"
        loses_private = "def solve(data): return -1 if len(data)==1 else len(set(data))"
        for code, eligible in [(GOOD, False), (PROGRAM, True), (loses_one, True), (loses_private, True)]:
            selection = evolution.Selection(
                trust="use", pending=Alternative(code, "previous", eligible)
            )
            self.assertIsNone(selection.pending_scores("image", ctx.suite, PROGRAM, {}))
        selection = evolution.Selection(trust="use", pending=Alternative(GOOD, "previous", True))
        self.assertIsNone(selection.pending_scores("image", ctx.suite, PROGRAM, {digest(GOOD): {}}))
        with patch.object(evolution, "measure", side_effect=ExecutionFailure("failed")):
            self.assertIsNone(selection.pending_scores("image", ctx.suite, PROGRAM, {}))

    def test_rejected_repair_needs_a_reproduced_public_counterexample_to_protect_the_seed(self):
        project = evolution.Project.read(self.seed(GOOD, MIXED))
        key = "case-000"
        for i, (origin, violations, simulation, protected) in enumerate((
            ("generated", {"grader": "case matters"}, REFERENCE, True),
            ("generated", {"grader": "case matters"}, FOLDED, False),
            ("generated", {"grader": "wrong", "program": "wrong"}, REFERENCE, False),
            ("supplied", {"grader": "case matters"}, REFERENCE, False),
        )):
            folder = self.root / f"evidence-{i}"
            folder.mkdir()
            project.snapshot["evaluation_origin"] = origin
            self.experiment.side_effect = lambda *args, v=violations: {"violations": {key: v}}
            self.client.complete.side_effect = [
                receipt({"source": simulation}), finding(),
                plan("repair_evaluator", key, trust="hold " + key),
            ]
            with patch.object(Calibration, "verify", side_effect=Rejected("Unconfirmed")):
                decision, revision = evolution._review(
                    project, GOOD, self.client, "model", "both", folder, [], False, set(), {}
                )
            self.assertEqual(decision["status"], "rejected")
            self.assertIsNone(revision)
            self.assertEqual(decision.get("counterexamples", {}), {key: digest("2")} if protected else {})
            self.assertEqual("local hold" in decision["feedback"], protected)

    def test_a_later_use_cannot_publish_the_disputed_answer(self):
        config = self.seed(GOOD, MIXED)
        reviews = [
            ({"status": "rejected", "trust": "hold", "disputed": ("case-000",),
              "counterexamples": {"case-000": digest("2")}}, None),
            ({"status": "continue", "trust": "use"}, None),
        ]

        def run(project, batch_id, rounds, archive, scores):
            archive[digest(WEAK)] = WEAK
            scores[digest(WEAK)] = {"development": 2, "comparison": 2}
            return {"status": "policy_updated"}, []

        with (
            patch.object(evolution, "_review", side_effect=reviews),
            patch.object(evolution, "_execute", side_effect=run),
            patch.object(evolution, "confirm") as confirm,
        ):
            out = evolution.evolve(
                config=config, output=self.root / "objection", mode="both", batches=1
            )
        confirm.assert_not_called()
        self.assertEqual(out["candidate"], digest(WEAK))
        self.assertEqual(out["selected"], digest(GOOD))
        self.assertEqual(out["confirmation"], {
            "outcome": "held", "reason": "unresolved_counterexample", "cases": ["case-000"],
        })

    def test_a_counterexample_only_protects_its_answer_until_verified_resolution(self):
        suite = self.context(GOOD, MIXED).suite
        guard = evolution.Selection(counterexamples={"case-000": {digest("2")}})
        self.assertIsNone(guard.check_counterexamples("image", suite, GOOD, PROGRAM))
        self.assertIsNone(guard.check_counterexamples("image", suite, WEAK, GOOD))
        with patch.object(evolution, "measure", side_effect=ExecutionFailure("timeout")):
            self.assertEqual(
                guard.check_counterexamples("image", suite, GOOD, WEAK)["reason"],
                "unreliable_execution",
            )
        guard.update({"trust": "use", "prior_disputed": ("case-001",)}, suite, None)
        self.assertIn("case-000", guard.counterexamples)
        guard.update({"trust": "use", "prior_disputed": ("case-000",)}, suite, None)
        self.assertEqual(guard.counterexamples, {})
        guard.counterexamples = {"case-000": {digest("2")}, "case-001": {digest("0")}}
        binding = MIXED.replace("len({v.lower() for v in data})", "len(set(data))")
        corrected = self.context(GOOD, binding).suite
        revision = Revision(binding, corrected, 1, True, "confirmed_reference_error", 1)
        guard.update({"trust": "use"}, suite, revision)
        self.assertEqual(guard.counterexamples, {"case-001": {digest("0")}})

    def test_terminal_oracle_can_protect_a_correct_program_from_a_trusted_wrong_grader(self):
        config = self.seed(GOOD, MIXED)
        self.client.complete.side_effect = [
            finding(),
            plan("continue_program_rsi"),
            receipt(COMPATIBLE),
            receipt({"source": "def generate(seed): return ['FR', 'fr', str(seed)]"}),
            receipt({"source": "def generate(seed): return ['NX', 'nx', str(seed)]"}),
            receipt({"source": REFERENCE}),
            receipt({"source": REFERENCE}),
            receipt({"requirement": "", "finding": "", "invariant": ""}),
        ]

        def run(project, batch_id, rounds, archive, scores):
            archive[digest(WEAK)] = WEAK
            scores[digest(WEAK)] = {"development": 2, "comparison": 2}
            return {"status": "policy_updated"}, []

        with patch.object(evolution, "_execute", side_effect=run):
            out = evolution.evolve(
                config=config, output=self.root / "conflict", mode="both", batches=1
            )
        self.assertEqual(out["candidate"], digest(WEAK))
        self.assertEqual(out["confirmation"]["reason"], "oracle_conflict")
        self.assertEqual(out["confirmation"]["reference"]["status"], "corroborated")
        self.assertEqual(Path(out["program"]).read_text(), GOOD)
        self.assertEqual((self.root / "conflict/candidate.py").read_text(), WEAK)
        self.assertNotIn("private", self.client.complete.call_args.args[0].prompt)

    def test_exhausted_planning_preserves_one_test_for_the_previous_challenger(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(), plan("continue_program_rsi"), plan("continue_program_rsi"),
            *confirmation_drafts(),
        ]

        def run(project, batch_id, rounds, archive, scores):
            if batch_id == "batch-1":
                archive[digest(GOOD)] = GOOD
                scores[digest(GOOD)] = {"development": 2, "comparison": 2}
                return {"status": "policy_updated"}, []
            return {"status": "planning_exhausted", "actions": []}, []

        with patch.object(evolution, "_execute", side_effect=run) as execute:
            report = evolution.evolve(
                config=config, output=self.root / "exhausted", mode="both", batches=3,
                outer_model="research", confirmation_model="final",
            )
        self.assertEqual(report["confirmation_model"], "final")
        self.assertEqual(
            [call.args[0].model for call in self.client.complete.call_args_list],
            ["research"] * 3 + ["final"] * 4,
        )
        frozen = json.loads((self.root / "exhausted/confirmation/plan.json").read_text())
        self.assertEqual(frozen["model"], "final")
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(report["status"], "planning_exhausted")
        self.assertEqual(report["confirmation"]["reason"], "replicated_gain")
        self.assertEqual(report["selected"], digest(GOOD))
        self.assertEqual(Path(report["program"]).read_text(), GOOD)

    def test_failed_summary_spends_one_batch_and_restarts_from_the_trusted_seed(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(), plan("continue_program_rsi"), finding(), plan("continue_program_rsi"),
        ]
        with patch.object(evolution, "run_batch", side_effect=[
            evolution.MemorySummaryExhausted("invalid"), self.batch(),
        ]) as run:
            report = evolution.evolve(
                config=config, output=self.root / "restart", mode="both", batches=2
            )
        self.assertEqual(run.call_count, 2)
        first, second = report["batches"]
        self.assertEqual(first["status"], "summary_exhausted")
        self.assertEqual(first["actions"], [])
        self.assertEqual(first["restart"], second["run_id"])
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["suite"], second["suite"])
        self.assertEqual(report["selected"], digest(PROGRAM))
        self.assertEqual(report["status"], "budget_exhausted")
        self.assertEqual(report["versions"], [])

    def test_final_summary_failure_only_confirms_earlier_eligible_edits(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(), plan("continue_program_rsi"), plan("continue_program_rsi"),
            *confirmation_drafts(),
        ]

        def run(project, batch_id, rounds, archive, scores):
            if batch_id == "batch-1":
                archive[digest(GOOD)] = GOOD
                scores[digest(GOOD)] = {"development": 2, "comparison": 2}
                return {"status": "policy_updated"}, []
            raise evolution.MemorySummaryExhausted("invalid")

        with patch.object(evolution, "_execute", side_effect=run):
            report = evolution.evolve(
                config=config, output=self.root / "summary", mode="both", batches=2
            )
        self.assertEqual(report["status"], "summary_exhausted")
        self.assertEqual(report["confirmation"]["reason"], "replicated_gain")
        self.assertEqual(report["selected"], digest(GOOD))
        with (
            patch.object(evolution, "run_batch", side_effect=evolution.MemorySummaryExhausted()),
            self.assertRaises(evolution.MemorySummaryExhausted),
        ):
            evolution.evolve(config=config, output=self.root / "fixed", batches=2)

    def test_dispatch_failure_never_publishes_the_provisional_candidate(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(), plan("continue_program_rsi"), DispatchError("unresolved")
        ]

        def run(project, batch_id, rounds, archive, scores):
            archive[digest(GOOD)] = GOOD
            scores[digest(GOOD)] = {"development": 2, "comparison": 2}
            return {"status": "policy_updated"}, []

        folder = self.root / "pending"
        with patch.object(evolution, "_execute", side_effect=run), self.assertRaises(DispatchError):
            evolution.evolve(config=config, output=folder, mode="both", batches=1)
        report = json.loads((folder / "evolution.json").read_text())
        self.assertEqual(report["status"], "running")
        self.assertEqual(report["selected"], digest(PROGRAM))
        self.assertEqual((folder / "best.py").read_text(), PROGRAM)
        self.assertEqual((folder / "candidate.py").read_text(), GOOD)
        self.assertEqual(self.client.complete.call_count, 3)

    def test_invalid_trust_and_held_finish_are_not_success(self):
        config = self.seed(GOOD)
        self.client.complete.side_effect = [
            plan("continue_program_rsi"),
            plan("finish", trust="hold"),
            plan("finish", trust="maybe"),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            out = evolution.evolve(
                config=config, output=self.root / "unfinished", mode="both", batches=2
            )
        self.assertEqual(out["status"], "budget_exhausted")
        self.assertEqual(
            [d["status"] for d in out["decisions"]],
            ["continue", "rejected", "rejected"],
        )
        self.assertEqual(out["batches"][-1]["trust"], "hold")

    def test_invalid_extension_preserves_trust_but_can_never_release_a_hold(self):
        config = self.seed(GOOD)
        for first, second, expected in (
            ("use", "use", "use"),
            ("hold", "use", "hold"),
            ("use", "hold", "hold"),
            ("use", "unknown", "hold"),
        ):
            with self.subTest(first=first, second=second):
                self.client.complete.side_effect = [
                    plan("continue_program_rsi", trust=first),
                    plan("add_tasks", trust=second),
                ]
                with patch.object(evolution, "run_batch", return_value=self.batch()):
                    result = evolution.evolve(
                        config=config,
                        output=self.root / (first + "-" + second),
                        mode="both",
                        batches=2,
                        reviews=1,
                    )
                rejected = result["decisions"][-1]
                self.assertEqual(rejected["status"], "rejected")
                self.assertEqual(rejected.get("preserve_trust", False), second == "use")
                self.assertEqual(result["batches"][-1]["trust"], expected)
                self.assertEqual(result["initial_suite"], result["suite"])
                self.assertEqual(result["versions"], [])

    def test_malformed_task_without_trials_can_only_request_a_fresh_public_example(self):
        ctx = self.context(WEAK)
        dev = checks.measure("image", WEAK, ctx.suite.development)
        draft = {"dimension": "distinct spellings", "input": '["X","x"]', "expected": "2"}
        self.client.complete.side_effect = [
            plan("add_tasks", "case-000"), receipt(draft),
            plan("add_tasks", "case-000"), receipt({**draft, "input": '["one","one"]'}),
        ]

        def request(path):
            path.mkdir()
            return propose(
                self.client, "model", path, mode="both", goal=GOAL,
                contract=ctx.contract, source=WEAK, development=dev, history=[],
            )

        proposal = request(self.root / "fresh")
        self.assertEqual(proposal.action, "add_tasks")
        self.assertEqual(proposal.probes, ({
            "dimension": "distinct spellings", "input": ["X", "x"], "expected": 2,
        },))
        prompt = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(prompt["development"], {k: d["input"] for k, d in dev.items()})
        self.assertEqual(set(prompt), {"goal", "reason", "development"})
        with self.assertRaisesRegex(evolution.InvalidExtension, "repeats"):
            request(self.root / "repeat")
        self.assertEqual(self.client.complete.call_count, 4)

    def test_one_public_id_uses_the_same_checks_as_a_list_without_a_restatement(self):
        trial = {"prediction": probe(["A", "a"], 99), "simulation": {"answer": 2}}
        dev = {"case-000": probe(["b"], 1)}

        def request(action, value):
            folder = self.root / str(self.client.complete.call_count)
            folder.mkdir()
            self.client.complete.return_value = receipt({
                **json.loads(plan(action).text), "probes": value,
            })
            return propose(
                self.client, "model", folder, mode="both", goal=GOAL, contract="text",
                source=WEAK, development={k: {**v, "passed": True} for k, v in dev.items()},
                history=[{"batch": 1}], experiment={"trials": {"trial_0": trial}},
            )

        for action, key in (
            ("repair_evaluator", "case-000"), ("repair_evaluator", "trial_0"),
            ("add_tasks", "trial_0"), ("continue_program_rsi", "trial_0"),
        ):
            self.assertEqual(request(action, key), request(action, json.dumps([key])))
        self.assertEqual(self.client.complete.call_count, 8)
        self.assertEqual(request("continue_program_rsi", "case-000").focus, ())
        mixed = request("continue_program_rsi", '["case-000","trial_0","case-000"]')
        self.assertEqual(mixed.focus, ((trial["prediction"]["dimension"], ["A", "a"]),))
        self.assertEqual(mixed.trust, "use")
        for action, value in (
            ("continue_program_rsi", '["trial_0","case-999"]'), ("finish", "trial_0"),
            ("continue_program_rsi", "trial_0 trial_1"),
        ):
            with self.assertRaises(ValueError):
                request(action, value)
        self.assertEqual(self.client.complete.call_count, 13)

    def test_malformed_probe_recovery_can_only_select_public_ids(self):
        ctx = self.context(GOOD, MIXED)
        dev = checks.measure("image", GOOD, ctx.suite.development)
        key = next(iter(dev))
        bad = receipt(
            {
                "trust": "hold",
                "next_action": "repair_evaluator",
                "diagnosis": "Audit miscount",
                "requirement": "",
                "probes": "invalid",
            }
        )
        self.client.complete.side_effect = [
            bad,
            receipt({"ids": json.dumps([key])}),
            bad,
            receipt({"ids": json.dumps([probe(["z"], 1)])}),
        ]

        def request(name):
            d = self.root / name
            d.mkdir()
            return propose(
                self.client,
                "model",
                d,
                mode="both",
                goal=GOAL,
                contract=ctx.contract,
                source=GOOD,
                development=dev,
                history=[],
            )

        proposal = request("valid")
        self.assertEqual(proposal.trust, "hold")
        self.assertEqual(proposal.audit, ((dev[key]["dimension"], dev[key]["input"]),))
        with self.assertRaisesRegex(ValueError, "public input IDs"):
            request("bad")

    def test_evaluation_cannot_earn_admission_or_publish_rejected_code(self):
        config = self.seed()

        def attempt(cfg, **kwargs):
            repo, snap, suite = evolution.load_snapshot(cfg)
            child = repo.commit(snap["revision"], GOOD, snap["measured_at"])
            folder = cfg.source_directory / "execution" / "candidate"
            folder.mkdir()
            data = {
                "suite_id": suite.suite_id,
                "child": child,
                "outcome": {"action_id": "candidate", "admission_fate": "rejected"},
                "development": checks.measure("image", GOOD, suite.development),
                "comparison": {child: checks.measure("image", GOOD, suite.validation)},
            }
            (folder / "measurements.json").write_text(json.dumps(data))
            return self.batch(
                SimpleNamespace(
                    action_id="candidate",
                    evidence_tier=SimpleNamespace(value="adaptive_b"),
                    effectiveness=SimpleNamespace(
                        label=SimpleNamespace(value="failure")
                    ),
                    evaluation_validity=SimpleNamespace(value="valid"),
                )
            )

        with patch.object(evolution, "run_batch", side_effect=attempt):
            out = evolution.evolve(config=config, output=self.root / "fixed", batches=1)
        self.assertEqual(out["initial"], out["selected"])
        self.assertEqual(Path(out["program"]).read_text(), PROGRAM)
        self.assertNotIn(digest(GOOD), out["scores"])

    def test_misspelled_probe_ids_can_be_restated_without_changing_action(self):
        ctx = self.context()
        dev = checks.measure("image", PROGRAM, ctx.suite.development)
        prediction = probe(["a", "b", "a"], 2)
        self.client.complete.side_effect = [
            plan("add_tasks", "trial-1", trust="hold case-000"),
            receipt({"ids": '["trial_1"]'}),
        ]
        result = propose(
            self.client,
            "model",
            self.root,
            mode="both",
            goal=GOAL,
            contract=ctx.contract,
            source=PROGRAM,
            development=dev,
            history=[],
            experiment={"trials": {"trial_1": {"prediction": prediction}}},
        )
        self.assertEqual(result.probes, (prediction,))
        self.assertEqual(result.action, "add_tasks")
        self.assertEqual(result.disputed, ("case-000",))
        restate = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(restate["choices"], {"trial_1": prediction})

    def test_public_screen_repairs_a_failed_module_without_label_feedback(self):
        ctx = self.context()
        broken = {**COMPATIBLE, "input_check": "import missing\ndef violation(x): return None"}
        self.client.complete.side_effect = [
            receipt(broken), receipt({"preconditions": "", "input_check": COMPATIBLE["input_check"]}),
        ]
        with patch.object(
            author, "answers",
            side_effect=[ExecutionFailure("failed import"), [{"answer": None}], [{"answer": None}]],
        ):
            _, invalid = ctx.screen_public([probe(["fresh"], 1)])
        self.assertEqual(invalid, set())
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual(prompts, [
            {"goal": GOAL, "proposed_inputs": [["fresh"]]}, {"goal": GOAL},
        ])

    def test_uncited_objections_leave_optional_inputs_unverified(self):
        spec = {
            **COMPATIBLE,
            "input_check": "def violation(x): return 'too long' if len(x) > 2 else None",
        }
        project = evolution.Project.read(self.seed())
        self.client.complete.side_effect = [
            receipt({"source": "def generate(seed): return 'size', ['z'] * (3 if seed else 2)"}),
            receipt(spec),
        ]
        valid = (("size", ["z", "z"]),)
        self.assertEqual(coverage.explore(self.client, "model", self.root / "draws", project), valid)

        ctx = self.context()
        ctx.coverage = (*valid, ("long", ["q"] * 3))
        self.client.complete.return_value = receipt(spec)
        self.client.complete.side_effect = None
        _, excluded = ctx.screen_public([probe(["a"] * 3, 1), probe(["a"] * 2, 1)])
        self.assertEqual(excluded, {'["a","a","a"]'})
        self.assertEqual(ctx.coverage, valid)

    def test_uncited_objection_to_an_optional_private_pair_cannot_change_scores(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt({
                **COMPATIBLE,
                "input_check": "def violation(x): return 'too long' if len(x) > 2 else None",
            }),
            receipt({"case_0": '["unseen","unseen","unseen"]'}),
        ]
        with self.assertRaisesRegex(Rejected, "new pairs failed"):
            ctx.verify(Proposal("add_tasks", "test", (probe(["z", "z"], 1),)))
        self.assertEqual(self.client.complete.call_count, 4)
        for call in self.client.complete.call_args_list:
            self.assertNotIn("unseen", call.args[0].prompt)

    def test_domain_check_cannot_see_private_cases_or_labels(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(),
            plan("add_tasks", probe(["z", "z"], 1)),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(
                {
                    **COMPATIBLE,
                    "input_check": "def violation(data): return 'a list' if len(data)>2 else None",
                }
            ),
            receipt({"case_0": '["unseen","unseen","unseen"]'}),
        ]
        with patch.object(evolution, "run_batch", return_value=self.batch()):
            report = evolution.evolve(
                config=config,
                output=self.root / "domain",
                mode="both",
                batches=1,
                reviews=1,
            )
        prompt = json.loads(self.client.complete.call_args_list[-2].args[0].prompt)
        self.assertEqual(prompt, {"goal": GOAL, "proposed_inputs": [["z", "z"]]})
        self.assertEqual(report["versions"], [])
        self.assertEqual(report["suite"], report["initial_suite"])
        decision = report["decisions"][0]
        self.assertIn("independent input", decision["feedback"])
        self.assertNotIn("unseen", json.dumps(decision))

    def test_invalid_public_probe_does_not_block_a_verified_correction(self):
        ctx = self.context(WEAK, MIXED)
        ctx.coverage = (("valid", ["A", "a"]), ("invalid", ["B", "b", "b"]))
        spec = {
            **COMPATIBLE,
            "input_check": "def violation(x): return 'a list' if len(x) > 2 else None",
        }
        self.client.complete.side_effect = [
            receipt({"case_0": "accept", "case_1": "accept", "case_2": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(spec),
            receipt({"source": REFERENCE}),
            receipt({"case_0": '["Fresh","fresh"]'}),
            derivation(),
        ]
        revision = ctx.verify(Proposal(
            "repair_evaluator", "check", (
                probe(["ONE", "one"], 2), probe(["A", "a"], 2), probe(["B", "b", "b"], 2)
            )
        ))
        self.assertEqual(revision.changed_answers, 2)
        self.assertEqual(len(revision.suite.tasks), len(ctx.suite.tasks) + 1)
        self.assertEqual(inputs(revision.suite)[-1][1:], [["A", "a"], ["Fresh", "fresh"]])
        prompts = [json.loads(c.args[0].prompt) for c in self.client.complete.call_args_list]
        self.assertEqual(prompts[2]["proposed_inputs"], [["A", "a"], ["B", "b", "b"]])
        self.assertNotIn(["B", "b", "b"], prompts[3]["unlabeled_inputs"])
        self.assertEqual(set(prompts[4]["development"]), {"case_0"})
        self.assertNotIn("Fresh", str(prompts))

    def test_invalid_probe_alone_cannot_authorize_relabeling(self):
        ctx = self.context(WEAK, MIXED)
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt({**COMPATIBLE, "input_check": "def violation(x): return 'a list'"}),
        ]
        with self.assertRaisesRegex(Rejected, "independent input"):
            ctx.verify(Proposal("repair_evaluator", "check", (probe(["B", "b"], 2),)))
        self.assertEqual(self.client.complete.call_count, 3)

    def test_archive_failure_keeps_prior_version_and_scores(self):
        config = self.seed()
        self.client.complete.side_effect = [
            finding(),
            plan("add_tasks", probe(["a", "a", "a"], 1)),
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["q","q","q"]'}),
        ]
        with (
            patch.object(evolution, "run_batch", return_value=self.batch()) as run,
            patch.object(
                evolution,
                "_score",
                side_effect=[
                    {"development": 1, "comparison": 1},
                    ExecutionFailure("private failure"),
                ],
            ),
        ):
            report = evolution.evolve(
                config=config,
                output=self.root / "rollback",
                mode="both",
                batches=1,
                reviews=1,
            )
        run.assert_called_once()
        self.assertEqual(
            report["scores"], {report["initial"]: report["initial_scores"]}
        )
        self.assertEqual(report["versions"], [])
        self.assertEqual(report["decisions"][0]["status"], "rejected")
        self.assertNotIn("added", report["decisions"][0])
        self.assertNotIn("private failure", json.dumps(report))

    def test_sandbox_execution_errors_are_distinct_from_launch_errors(self):
        for code, kind in (
            (1, ExecutionFailure),
            (137, ExecutionFailure),
            (125, ValueError),
        ):
            with (
                self.subTest(code=code),
                patch.object(
                    sandbox.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=code),
                ),
            ):
                with self.assertRaises(ValueError) as result:
                    sandbox.invoke("image", GOOD, "solve", [[]])
                self.assertIs(type(result.exception), kind)

    def test_daemon_launch_failure_has_one_retry_before_the_entrypoint_only(self):
        failure = b"docker: Error response from daemon: failed to create task"
        for diagnostic, recover, attempts in (
            (failure, True, 2), (failure, False, 2),
            (b"WARNING: host limits\n" + failure, True, 2),
            (sandbox._STARTED + b"\n" + failure, False, 1),
            (failure + sandbox._STARTED, False, 1), (b"unknown", False, 1),
        ):
            calls = []

            def run(
                command, *, input, stderr, stdout, timeout, check,
                calls=calls, recover=recover, diagnostic=diagnostic,
            ):
                calls.append((command[command.index("--name") + 1], input, timeout))
                if len(calls) == 2 and recover:
                    stdout.write(b'[{"answer": 0}]')
                    return SimpleNamespace(returncode=0)
                stderr.write(diagnostic)
                return SimpleNamespace(returncode=125)

            with self.subTest(diagnostic=diagnostic, recover=recover), patch.object(
                sandbox.subprocess, "run", side_effect=run,
            ):
                if recover:
                    self.assertEqual(sandbox.invoke("image", GOOD, "solve", [[]]), [{"answer": 0}])
                else:
                    with self.assertRaises(ValueError):
                        sandbox.invoke("image", GOOD, "solve", [[]])
                self.assertEqual(len(calls), attempts)
                if attempts == 2:
                    self.assertNotEqual(calls[0][0], calls[1][0])
                    self.assertEqual(calls[0][1], calls[1][1])
                    self.assertLessEqual(calls[1][2], calls[0][2])

    def test_candidate_failure_keeps_cost_and_parent_failures_propagate(self):
        project = evolution.Project.read(self.seed())
        ctx = MagicMock()
        work = ctx.unit_of_work.return_value.__enter__.return_value
        work.evaluation_plans.plan_for_action.return_value.plan.cells = Census(
            project.suite
        ).cells
        repo = Repository(project.root / "program")
        runner = environment.Runner(
            ctx,
            repo,
            project.snapshot,
            project.suite,
            self.client,
            "model",
            self.root,
            None,
            None,
            None,
        )
        action = SimpleNamespace(
            action_id="attempt",
            direction=SimpleNamespace(
                resolved_scope=("src/solution.py",),
                new_paths=(),
                implementation_direction="Count distinct words.",
                failure_mechanism="Duplicates",
            ),
            parent_commit_sha=project.snapshot["revision"],
            parent_id="root",
            created_at=environment.utc_now(),
        )
        fence = SimpleNamespace(fence_id="fence", runner_id="runner")
        self.client.complete.return_value = receipt({"source": GOOD})
        failure = ExecutionFailure("private diagnostic")
        with patch.object(environment, "assert_action_execution_fence_live"):
            with patch.object(
                environment, "measure", side_effect=[{}, {}, {}, failure]
            ):
                result = runner.execute(action, fence)
            self.assertEqual(result.worker.cost_usd, 0.01)
            self.assertNotIn("private diagnostic", str(result))
            self.assertFalse((self.root / "attempt" / "measurements.json").exists())
            with (
                patch.object(environment, "measure", side_effect=[{}, failure]),
                self.assertRaises(ExecutionFailure),
            ):
                runner.execute(action, fence)
            self.client.complete.assert_called_once()

    def test_last_batch_edit_can_be_compared_and_retested_after_new_evidence(self):
        config = self.seed()
        # One paired win originally fails the conservative lower bound.
        self.experiment.side_effect = lambda *args: (
            investigate(*args) if args[-1] else {}
        )
        self.client.complete.side_effect = [
            finding(),
            plan("continue_program_rsi"),
            receipt(
                {
                    "compare": "candidate_0",
                    "hypothesis": "Two nonadjacent repeats",
                    "invariant": "",
                    "simulate": "no",
                    "shortcut": "",
                    "requirement": "unique words",
                    "trials": json.dumps([probe(["a", "b", "a", "b"], 2)]),
                }
            ),
            receipt({"source": REFERENCE}),
            finding(probe(["z", "z", "z"], 1)),
            plan("add_tasks", "trial_0"),
            receipt({"case_0": "accept"}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["private-new","q","private-new"]'}),
            *confirmation_drafts(),
        ]

        def run(cfg, *, batch_id, **kw):
            if batch_id != "batch-1":
                return self.batch()
            repo, snap, suite = evolution.load_snapshot(cfg)
            child = repo.commit(snap["revision"], GOOD, snap["measured_at"])
            folder = cfg.source_directory / "execution" / "candidate"
            folder.mkdir()
            data = {
                "suite_id": suite.suite_id,
                "child": child,
                "outcome": {
                    "action_id": "candidate",
                    "admission_fate": "rejected",
                    "constraints_pass": True,
                    "attribution": "attributable",
                    "validity": "valid",
                    "primary_delta_mean": 0.5,
                    "primary_delta_lower": -0.25,
                },
                "development": checks.measure("image", GOOD, suite.development),
                "comparison": {child: checks.measure("image", GOOD, suite.validation)},
            }
            (folder / "measurements.json").write_text(json.dumps(data))
            return self.batch(
                SimpleNamespace(
                    action_id="candidate",
                    evidence_tier=SimpleNamespace(value="adaptive_b"),
                    effectiveness=SimpleNamespace(
                        label=SimpleNamespace(value="failure")
                    ),
                    evaluation_validity=SimpleNamespace(value="valid"),
                )
            )

        with patch.object(evolution, "run_batch", side_effect=run):
            report = evolution.evolve(
                config=config,
                output=self.root / "comparison",
                mode="both",
                batches=2,
                reviews=1,
            )
        first = report["batches"][0]
        self.assertEqual(first["actions"][0]["admission"], "rejected")
        self.assertNotIn(digest(GOOD), first["scores"])
        retest = report["versions"][0]["reassessment"]
        self.assertTrue(retest["admitted"])
        self.assertGreater(retest["lower"], 0)
        self.assertEqual(retest["evidence"]["measured_blocks"], 3)
        self.assertEqual(retest["fresh_gain"], 1)
        self.assertEqual(report["selected"], digest(GOOD))
        prompts = [
            json.loads(call.args[0].prompt)
            for call in self.client.complete.call_args_list
        ]
        self.assertIn("candidate_0", prompts[2]["candidate_changes"])
        alternative = prompts[2]["candidate_changes"]["candidate_0"]
        self.assertEqual(alternative["gains"], ["case-000"])
        self.assertEqual(alternative["losses"], [])
        self.assertIn("len(set(data))", alternative["diff"])
        self.assertNotIn("candidate_0", json.dumps(prompts[4]))
        self.assertEqual(
            prompts[5]["experiment"]["trials"]["trial_1"]["alternative"], {"answer": 1}
        )
        for secret in ("private", "primary_delta", "admission_fate", digest(GOOD)):
            self.assertNotIn(secret, json.dumps(prompts))

    def test_reassessment_requires_more_than_a_repeat_vote(self):
        ctx = self.context()
        alt = Alternative(GOOD, "prior-action", True)
        self.assertIsNone(reassess("image", ctx.suite, ctx.suite, PROGRAM, alt))
        # New evidence where both versions succeed cannot rehabilitate a rejection.
        extra = ADAPTER.replace(
            '["empty", [], ["private"]]',
            '["empty", [], ["private"]], ["new", ["i"], ["k"]]',
        )
        _, suite, _ = checks.design("image", GOAL, extra)
        result = reassess("image", ctx.suite, suite, PROGRAM, alt)
        self.assertFalse(result["admitted"])
        self.assertEqual(result["fresh_gain"], 0)
        self.assertLess(result["lower"], 0)
        self.assertIsNone(
            reassess(
                "image", ctx.suite, suite, PROGRAM, Alternative(GOOD, "other", False)
            )
        )
        self.assertIsNone(
            reassess("image", self.context(adapter=MIXED).suite, suite, PROGRAM, alt)
        )
        evidence = {
            "admission_fate": "rejected",
            "attribution": "attributable",
            "validity": "valid",
            "constraints_pass": True,
            "primary_delta_mean": 0.1,
            "primary_delta_lower": -0.1,
        }
        self.assertTrue(weak_gain(evidence))
        self.assertTrue(valid_rejection({**evidence, "primary_delta_mean": -0.75}))
        for k, v in (
            ("constraints_pass", False),
            ("primary_delta_mean", 0),
            ("validity", "missing"),
            ("attribution", "non_attributable"),
            ("admission_fate", "implementation_rejected"),
        ):
            self.assertFalse(weak_gain({**evidence, k: v}))
            self.assertEqual(valid_rejection({**evidence, k: v}), k == "primary_delta_mean")

    def test_candidate_handle_cannot_read_a_file_or_reveal_hidden_inputs(self):
        cfg = self.seed()
        project = evolution.Project.read(cfg)
        for i, (name, trial) in enumerate(
            (
                ("../../program", ["ok"]),
                ("candidate_0", ["private"]),
                ("candidate_0", ["x", "x"]),
            )
        ):
            self.client.complete.return_value = receipt(
                {
                    "compare": name,
                    "hypothesis": "test",
                    "invariant": "def violation(pair): return 'hidden'",
                    "simulate": "yes",
                    "shortcut": "",
                    "requirement": "",
                    "trials": json.dumps([probe(trial, 1)]),
                }
            )
            folder = self.root / str(i)
            folder.mkdir()
            with patch("agentpilot.project.proposals.answers") as run:
                result = investigate(
                    self.client,
                    "model",
                    folder,
                    project,
                    PROGRAM,
                    {},
                    [],
                    {"candidate_0": Alternative(GOOD, "public", True)},
                )
            if name == "candidate_0":
                self.assertEqual(
                    result,
                    {
                        "compared": name,
                        "public_gains": [],
                        "public_losses": [],
                        "trials": {},
                    },
                )
            else:
                self.assertFalse(result)
            run.assert_not_called()

    def test_only_gains_independent_of_dispute_can_be_reviewed(self):
        ctx = self.context()
        archive = {digest(PROGRAM): PROGRAM, digest(GOOD): GOOD}
        scores = {
            k: evolution._score("image", ctx.suite, v) for k, v in archive.items()
        }
        selection = evolution.Selection(trust="hold", disputed=("case-000",))

        def select():
            return selection.select(archive, scores, digest(PROGRAM), "image", ctx.suite, {})

        self.assertEqual(select(), digest(PROGRAM))
        selection.disputed = ("case-001",)
        self.assertEqual(select(), digest(GOOD))
        self.client.complete.assert_not_called()

    def test_only_known_development_ids_can_localize_a_hold(self):
        ctx = self.context()
        dev = checks.measure("image", PROGRAM, ctx.suite.development)

        def request(trust):
            self.client.complete.return_value = plan(
                "continue_program_rsi", trust=trust
            )
            folder = self.root / trust
            folder.mkdir()
            return propose(
                self.client,
                "model",
                folder,
                mode="both",
                goal=GOAL,
                contract=ctx.contract,
                source=PROGRAM,
                development=dev,
                history=[],
            )

        self.assertEqual(request("hold case-000 case-000").disputed, ("case-000",))
        self.assertTrue(request("hold").explicit_global_hold)
        for trust in ("hold trial_0", "hold case-000 case-999"):
            p = request(trust)
            self.assertEqual((p.trust, p.disputed), ("hold", ()))
            self.assertFalse(p.explicit_global_hold)
        with self.assertRaises(ValueError):
            request("use case-000")

    def test_text_comparisons_round_trip_without_type_coercion(self):
        ctx = self.context()
        self.client.complete.return_value = receipt(
            {"case_0": "null", "case_1": "[2,3]"}
        )
        cases = ctx.pair([probe("x", 1), probe([1], 1)])
        self.assertEqual([p[2] for p in cases], ["null", [2, 3]])
        self.assertEqual(
            json.loads(self.client.complete.call_args.args[0].prompt)["text_fields"],
            ["case_0"],
        )

    def test_pair_retries_only_malformed_descriptions_and_public_collisions(self):
        ctx = self.context()
        ctx.exposed.add('["seen"]')
        self.client.complete.side_effect = [
            receipt({"case_0": '["q"]', "case_1": "a description", "case_2": '["seen"]'}),
            receipt({"case_1": '["z"]', "case_2": '["w"]'}),
        ]
        result = ctx.pair([probe([v], 1) for v in ("a", "b", "c")])
        self.assertEqual([row[2] for row in result], [["q"], ["z"], ["w"]])
        retry = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(set(retry["development"]), {"case_1", "case_2"})
        self.assertEqual(
            retry["development"]["case_1"],
            {"dimension": "case sensitivity", "input": ["b"]},
        )
        self.assertIn("JSON", retry["errors"]["case_1"])
        self.assertIn("Repeated", retry["errors"]["case_2"])
        self.assertNotIn("private", json.dumps(retry))
        self.assertNotIn("expected", json.dumps(retry))

    def test_shared_answer_conflicts_require_three_answers_and_do_not_choose_an_action(self):
        def trial(program, grader, simulation):
            return {
                "prediction": probe(["A", "a"], 99),
                "program": program,
                "grader": grader,
                "simulation": simulation,
            }

        one, two, error = {"answer": 1}, {"answer": 2}, {"error": "invalid"}
        trials = {
            "trial_0": trial(two, two, one),  # The simulation can be wrong.
            "trial_1": trial(one, two, one),
            "trial_2": trial(two, two, error),
            "trial_3": trial(error, error, two),
            "trial_4": trial(two, two, two),  # Only the forecast disagrees.
        }
        self.client.complete.return_value = plan("continue_program_rsi")
        choice = propose(
            self.client, "model", self.root, mode="both", goal=GOAL, contract="text",
            source=GOOD, development={},
            history=[{"reason": "prior claim", "trust": "hold", "disputed": ["case-000"]}],
            experiment={"trials": trials, "hypothesis": "prior claim", "finding": "prior claim"},
        )
        self.client.complete.assert_called_once()
        request = self.client.complete.call_args.args[0]
        fields = list(request.response_schema["properties"])
        for order in (fields, sorted(fields)):
            self.assertLess(order.index("diagnosis"), order.index("next_action"))
        data = json.loads(request.prompt)
        self.assertEqual(data["observed_differences"]["shared_answer_conflicts"], ["trial_0"])
        self.assertEqual(data["experiment"]["trials"], trials)
        self.assertNotIn("prior claim", request.prompt)
        self.assertEqual(data["history"], [{"trust": "hold", "disputed": ["case-000"]}])
        self.assertEqual(choice.reason, "Inspect the observed gap.")
        self.assertEqual(choice.action, "continue_program_rsi")
        self.assertEqual(choice.trust, "use")

    def test_task_id_uses_blind_execution_without_overwriting_wrong_forecast(self):
        first = probe(["A", "a"], 99)
        trial = {
            "prediction": first,
            "program": {"answer": 1},
            "alternative": {"answer": 3},
            "grader": {"answer": 2},
            "simulation": {"answer": 2},
        }
        self.client.complete.return_value = plan("add_tasks", "trial_0")
        choice = propose(
            self.client, "model", self.root, mode="both", goal=GOAL, contract="text",
            source=WEAK, development={}, history=[], experiment={"trials": {"trial_0": trial}},
        )
        self.assertEqual(choice.probes, (probe(["A", "a"], 2),))
        self.assertEqual(first["expected"], 99)
        data = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(
            data["observed_differences"],
            {
                "current_development": [],
                "program_trials": ["trial_0"],
                "alternative_trials": ["trial_0"],
                "prediction_trials": ["trial_0"],
            },
        )
        self.assertEqual(
            set(data["allowed_actions"]),
            {"add_tasks", "repair_evaluator", "continue_program_rsi"},
        )

    def test_search_only_surfaces_new_public_differences_and_keeps_predictions_separate(self):
        project = evolution.Project.read(self.seed())
        generated = [
            probe(["one", "one"], 1),
            probe(["equal"], 1),
            probe(["a", "a"], 99),
            probe(["a", "a"], 99),
        ]
        self.client.complete.return_value = receipt(
            {"source": f"def generate(covered): return {generated!r}"}
        )
        exposed = set()
        evidence = {"compared": "candidate_0", "trials": {}}
        for _ in range(2):
            search_differences(
                self.client, "model", self.root, project, PROGRAM, GOOD, evidence, exposed
            )
        self.assertEqual(self.client.complete.call_count, 1)
        self.assertEqual(evidence["search"], ["trial_0"])
        row = evidence["trials"]["trial_0"]
        self.assertEqual(row["prediction"]["expected"], 99)
        self.assertEqual(row["program"], {"answer": 2})
        self.assertEqual(row["alternative"], {"answer": 1})
        self.assertEqual(row["grader"], {"answer": 1})
        self.assertEqual(exposed, {'["a","a"]', '["equal"]'})
        data = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(set(data), {"goal", "program", "alternative", "hypothesis", "covered"})
        self.assertNotIn("private", json.dumps(data))
        self.assertNotIn("expected", json.dumps(data))

    def test_proposer_can_search_against_a_blind_simulation_without_nominating_an_edit(self):
        project = evolution.Project.read(self.seed())
        self.experiment.side_effect = investigate
        generated = [probe(["a", "a"], 99), probe(["other"], 1)]
        self.client.complete.side_effect = [
            experiment(probe(["same"], 1), simulate="yes"),
            receipt({"source": REFERENCE}),
            receipt({"source": f"def generate(seed): return {generated!r}[seed % 2]"}),
            finding(),
            plan("continue_program_rsi"),
        ]
        exposed = set()
        decision, revision = evolution._review(
            project, PROGRAM, self.client, "model", "both", self.root, [], False, exposed, {}
        )
        self.assertIsNone(revision)
        self.assertEqual(decision["status"], "continue")
        self.assertEqual(decision["search_differences"], 1)
        self.assertNotIn("compared", decision)
        prompts = [json.loads(call.args[0].prompt) for call in self.client.complete.call_args_list]
        self.assertNotIn(PROGRAM, str(prompts[1]))
        self.assertEqual(prompts[2]["alternative"], REFERENCE)
        found = prompts[-1]["experiment"]["trials"]["trial_1"]
        self.assertNotIn("alternative", found)
        self.assertEqual(found["prediction"]["expected"], 99)
        self.assertEqual(found["simulation"], {"answer": 1})
        self.assertEqual(found["program"], {"answer": 2})
        self.assertEqual(exposed, {'["same"]', '["a","a"]', '["other"]'})
        self.assertNotIn("private", json.dumps(prompts))

    def test_nominated_fix_can_share_a_second_error_with_the_grader(self):
        project = evolution.Project.read(self.seed(adapter=MIXED))
        project.snapshot["evaluation_origin"] = "generated"
        self.experiment.side_effect = lambda *args: {
            "compared": "candidate_0",
            "trials": {"trial_0": {
                "prediction": probe(["aa", "aa"], 1),
                "program": {"answer": 2},
                "alternative": {"answer": 1},
                "grader": {"answer": 1},
            }},
        }
        examples = [probe(["R", "r", "R"], 99), probe(["other"], 1)]
        self.client.complete.side_effect = [
            receipt({"source": REFERENCE}),
            receipt({"source": f"def generate(seed): return {examples!r}[seed % 2]"}),
            finding(),
            plan("continue_program_rsi"),
        ]
        exposed = set()
        decision, revision = evolution._review(
            project, PROGRAM, self.client, "model", "both", self.root, [], False,
            exposed, {"candidate_0": Alternative(WEAK, "action", True)},
        )
        self.assertIsNone(revision)
        self.assertEqual(decision["candidate_differences"], 1)
        self.assertEqual(decision["search_differences"], 1)
        prompts = [json.loads(call.args[0].prompt) for call in self.client.complete.call_args_list]
        self.assertEqual(prompts[1]["program"], WEAK)
        self.assertEqual(prompts[1]["alternative"], REFERENCE)
        self.assertNotIn(PROGRAM, prompts[1].values())
        self.assertNotIn("expected", str(prompts[1]))
        self.assertNotIn("private", str(prompts))
        trial = prompts[-1]["experiment"]["trials"]["trial_1"]
        self.assertEqual(trial["program"], {"answer": 3})
        self.assertEqual(trial["grader"], {"answer": 1})
        self.assertEqual(trial["alternative"], trial["grader"])
        self.assertEqual(trial["simulation"], {"answer": 2})
        self.assertEqual(trial["prediction"]["expected"], 99)
        self.assertIn('["other"]', exposed)
        self.assertTrue((self.root / "candidate-search-trials.json").exists())
        with patch.object(self.client, "complete") as extra:
            search_differences(
                self.client, "model", self.root, project, PROGRAM, REFERENCE,
                prompts[-1]["experiment"], exposed, nominee=WEAK,
            )
        extra.assert_not_called()

    def test_edit_challenge_preserves_first_search_and_withholds_protected_batch(self):
        project = evolution.Project.read(self.seed())
        generated = [probe(["R", "r"], 2), probe(["private"], 1)]
        self.client.complete.return_value = receipt(
            {"source": f"def generate(seed): return {generated!r}[seed % 2]"}
        )
        evidence = {"trials": {}, "search": ["prior"]}
        with patch("agentpilot.project.proposals.answers", wraps=checks.answers) as run:
            search_differences(
                self.client, "model", self.root, project, PROGRAM, REFERENCE,
                evidence, set(), simulation=True, nominee=WEAK,
            )
        self.assertEqual([call.args[2] for call in run.call_args_list], ["generate"])
        self.assertEqual(evidence, {"trials": {}, "search": ["prior"]})
        self.assertFalse((self.root / "candidate-search-trials.json").exists())

    def test_only_generator_failures_can_trigger_simulation_search_repairs(self):
        project = evolution.Project.read(self.seed())
        broken = "def generate(seed): return missing(seed)"
        probes = [probe(["a", "a"], 1), probe(["private"], 1)]
        self.client.complete.side_effect = [
            receipt({"source": broken}),
            receipt({"source": f"def generate(seed): return {probes!r}[seed % 2]"}),
        ]
        exposed = set()
        evidence = {"trials": {}}
        search_differences(
            self.client, "model", self.root, project, PROGRAM, REFERENCE, evidence,
            exposed, simulation=True,
        )
        self.assertEqual(self.client.complete.call_count, 2)
        retry = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(retry["previous_source"], broken)
        self.assertNotIn("private", str(retry))
        self.assertEqual(evidence, {"trials": {}})
        self.assertFalse(exposed)
        self.assertFalse((self.root / "search-trials.json").exists())

    def test_search_skips_protected_or_invalid_batches_without_partial_feedback(self):
        project = evolution.Project.read(self.seed())
        for index, cases in enumerate((
            [probe(["a", "a"], 1), probe(["private"], 1)],
            [probe(["x", "x"], 1)],
            [probe(["a", "a"], 1)] * 65,
            [{"input": ["x"]}],
        )):
            folder = self.root / str(index)
            folder.mkdir()
            self.client.complete.return_value = receipt(
                {"source": f"def generate(covered): return {cases!r}"}
            )
            experiment = {"trials": {}}
            exposed = set()
            with patch("agentpilot.project.proposals.answers", wraps=checks.answers) as run:
                search_differences(
                    self.client, "m", folder, project, PROGRAM, GOOD, experiment, exposed
                )
            self.assertEqual([call.args[2] for call in run.call_args_list], ["generate"])
            self.assertEqual(experiment, {"trials": {}})
            self.assertFalse(exposed)
            self.assertFalse((folder / "search-trials.json").exists())

    def test_continuation_focus_contains_only_unlabelled_public_inputs(self):
        cfg = self.seed()
        project = evolution.Project.read(cfg)
        project.snapshot["evaluation_origin"] = "generated"
        self.experiment.side_effect = None
        samples = [["new", "New"], ["private"], ["x", "x"], []]
        self.experiment.return_value = {"trials": {
            f"trial_{i}": {
                "prediction": probe(x, 12345), "program": {"answer": 1}, "grader": {"answer": 1},
            } for i, x in enumerate(samples)
        }}
        with patch.object(evolution, "reconcile"), patch.object(Calibration, "simulate"):
            self.client.complete.side_effect = [
                plan("continue_program_rsi", "case-000", *[f"trial_{i}" for i in range(4)]),
            ]
            dec, revision = evolution._review(
                project, PROGRAM, self.client, "model", "both", self.root, [], False, set(), {},
            )
        self.assertIsNone(revision)
        self.assertEqual(dec["focus"], {"unscored_inputs": [["new", "New"]]})
        self.assertEqual(dec["status"], "continue")
        self.assertEqual(dec["trust"], "use")

    def test_duplicate_public_trials_are_not_counted_as_additional_evidence(self):
        ctx = self.context()
        example = probe(["repeat", "repeat"], 1)
        with self.assertRaisesRegex(Rejected, "conflicting"):
            ctx.verify(Proposal("add_tasks", "test", (example, {**example, "expected": 2})))
        self.client.complete.side_effect = [
            receipt({"case_0": "accept"}),
            receipt({"source": REFERENCE}),
            receipt(COMPATIBLE),
            receipt({"case_0": '["new","new"]'}),
        ]
        result = ctx.verify(Proposal("add_tasks", "test", (example, example)))
        self.assertEqual(len(result.suite.tasks), len(ctx.suite.tasks) + 1)

    def test_pair_transformation_only_receives_unlabeled_unresolved_public_inputs(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": '["new"]', "case_1": "description"}),
            receipt({"case_1": '["x"]'}),
            receipt({"source": 'def variant(case): return case["input"] * 2'}),
        ]
        rows = ctx.pair([probe(["y"], 1), probe(["x"], 1)])
        self.assertEqual([row[2] for row in rows], [["new"], ["x", "x"]])
        request = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(
            request["development"],
            {"case_1": {"input": ["x"], "dimension": "case sensitivity"}},
        )
        self.assertNotIn("new", json.dumps(request))
        self.assertEqual(set(request), {"goal", "contract", "development"})

    def test_later_pairing_can_find_a_new_variant_without_feedback_about_collisions(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": '["new"]', "case_1": "description"}),
            receipt({"case_1": '["x"]'}),
            receipt({"source": """
def variant(case):
    return [['x'], ['new'], ['unseen']][case['seed'] % 3]
"""}),
        ]
        rows = ctx.pair([probe(["y"], 1), probe(["x"], 1)])
        self.assertEqual([row[2] for row in rows], [["new"], ["unseen"]])
        self.assertEqual(self.client.complete.call_count, 3)

    def test_pair_checks_distinctness_on_the_native_value_under_a_cited_interface(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": "description"}),
            receipt({"case_0": "description"}),
            receipt({"source": "def variant(case): return {'input': case['input']}"}),
        ]
        with self.assertRaisesRegex(Rejected, "distinct"):
            ctx.pair([probe(["z"], 1)], spec=COMPATIBLE)
        self.assertEqual(self.client.complete.call_count, 3)

    def test_transform_can_repair_a_public_wrapper_echo_without_private_feedback(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": "description"}),
            receipt({"case_0": "description"}),
            receipt({"source": "def variant(case): return dict(case)"}),
            receipt({"source": 'def variant(case): return case["input"] * 2'}),
        ]
        self.assertEqual(ctx.pair([probe(["z"], 1)])[0][2], ["z", "z"])
        retry = json.loads(self.client.complete.call_args.args[0].prompt)
        self.assertEqual(set(retry), {
            "goal", "contract", "development", "previous_source", "preparation_error"
        })
        self.assertNotIn("private", str(retry))
        self.assertNotIn("expected", str(retry))
        self.assertNotIn("reference", str(retry))

    def test_transform_cannot_copy_a_public_case_or_retry_after_measurement(self):
        ctx = self.context()
        self.client.complete.side_effect = [
            receipt({"case_0": "description"}),
            receipt({"case_0": "description"}),
            receipt({"source": 'def variant(case): return case["input"]'}),
        ]
        with self.assertRaisesRegex(Rejected, "distinct"):
            ctx.pair([probe(["z"], 1)])
        self.assertEqual(self.client.complete.call_count, 3)

    def test_malformed_trial_list_preserves_only_a_valid_nomination(self):
        project = evolution.Project.read(self.seed())
        self.client.complete.return_value = receipt(
            {
                "compare": "candidate_0",
                "trials": "incomplete",
                "hypothesis": "bad input",
                "invariant": "",
                "simulate": "no",
                "shortcut": "",
                "requirement": "",
            }
        )
        decision = investigate(
            self.client, "model", self.root, project, PROGRAM,
            checks.measure("image", PROGRAM, project.suite.development),
            [], {"candidate_0": Alternative(GOOD, "edit", True, ("case-000", "case-001"))},
        )
        self.assertEqual(
            decision,
            {"compared": "candidate_0", "trials": {}, "public_gains": ["case-000"], "public_losses": []},
        )
