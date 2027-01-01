"""Exercise host and model preparation without a provider, Docker or a prebuilt benchmark."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agentpilot.app.runtime_config import load_app_config
from agentpilot.project import author, checks
from agentpilot.project.environment import load_snapshot
from agentpilot.project.evolution import Project, resolve_mode
from agentpilot.project.models import DispatchError, InvalidResponse, ask
from agentpilot.project.prepare import prepare
from agentpilot.project.repository import ENTRY
from agentpilot.project.sandbox import _BOOTSTRAP
from agentpilot.providers import AccountingStatus, ProviderReceipt

PROGRAM = "def solve(data):\n    return len(data)\n"
GOAL = "Count unique words in a list"
CONTRACT = "Input string array, output integer."
COMPATIBLE = {
    "preconditions": "",
    "input_check": "def violation(data): return None",
    "input_type": "array",
    "input_quote": "a list",
    "output_type": "any",
    "output_quote": "",
}
BASE = """
def reference(data):
    return len(set(data))

def development():
    return [["repeat", ["one", "one"]], ["empty", []]]

def controls():
    return [[["x", "x"], 1, 2], [[], 0, 1]]
"""
ADAPTER = (
    BASE
    + f"\nCONTRACT = {CONTRACT!r}\n"
    + """
def tasks():
    return [["repeat", ["one", "one"], ["b", "a", "b"]], ["empty", [], ["private"]]]
"""
)


def run_fixture(image, source, mode, inputs=()):
    # Only the trusted literal fixtures above are executed in this test process tree.
    packet = json.dumps({"source": source, "mode": mode, "inputs": inputs})
    result = subprocess.run(
        [sys.executable, "-IS", "-c", _BOOTSTRAP],
        input=packet,
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    return json.loads(result.stdout)


CONSISTENT = {
    "answer_check": "The observed answer agrees with the calculation.",
    "case": "none", "assessment": "", "expected": "",
}


def receipt(payload, **kwargs):
    return ProviderReceipt(
        provider="openrouter",
        model="model",
        attestation_id="test",
        text=json.dumps(payload),
        input_tokens=1,
        output_tokens=1,
        accounting_status=AccountingStatus.PROVIDER_REPORTED,
        cost_usd=0.01,
        **kwargs,
    )


class ProjectTests(unittest.TestCase):
    def test_string_comparison_is_already_encoded_by_the_response_schema(self):
        self.client.complete.return_value = receipt({"case_0": "123", "case_1": "x\0y\tz"})
        source = author.pair_cases(
            "image", "length", "def reference(data): return len(data)",
            "text", [["digits", "0"], ["split", "x"]], self.root, "model", self.client,
        )
        _, pairs, _ = run_fixture(
            "image", source + "\nCONTRACT='text'\ndef controls(): return []", "design"
        )
        self.assertEqual([p[2] for p in pairs], ["123", "x\0y\tz"])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(author, "invoke", run_fixture))
        self.enterContext(patch.object(checks, "invoke", run_fixture))
        self.enterContext(patch("agentpilot.project.prepare.resolve_image", return_value="image"))
        self.client = self.enterContext(patch("agentpilot.project.prepare.provider"))

    def inputs(self):
        program, adapter = self.root / "user.py", self.root / "eval.py"
        program.write_text(PROGRAM)
        adapter.write_text(ADAPTER)
        return {
            "goal": GOAL,
            "program": program,
            "adapter": adapter,
            "model": "model",
            "output": self.root / "job",
        }

    def test_host_files_are_read_only_and_handoff_runs_without_model_generation(self):
        args = self.inputs()
        report = prepare(**args)
        self.client.assert_not_called()
        self.assertEqual((report["pairs"], report["development_passed"]), (2, 1))
        self.assertEqual(
            json.loads(Path(report["manifest"]).read_text())["evaluation"]["kind"], "core_config"
        )
        config = load_app_config(report["config"])
        repo, snapshot, suite = load_snapshot(config)
        sha = snapshot["revision"]
        self.assertEqual(repo.read(sha), PROGRAM)
        self.assertEqual(repo.git("ls-files").splitlines(), [ENTRY])
        better = "def solve(data):\n    return len(set(data))\n"
        commit = repo.commit(sha, better, snapshot["measured_at"])
        self.assertEqual(repo.commit(sha, better, snapshot["measured_at"]), commit)
        self.assertEqual(repo.read(commit), better)
        self.assertTrue(
            all(row["passed"] for row in checks.measure("image", better, suite.validation).values())
        )
        self.assertEqual(repo.git("status", "--porcelain"), "")
        self.assertEqual(args["program"].read_text(), PROGRAM)
        self.assertEqual(args["adapter"].read_text(), ADAPTER)
        with self.assertRaises(FileExistsError):
            prepare(**args)

    def test_only_goal_repairs_duplicate_and_hides_comparison_from_program(self):
        args = self.inputs()
        args.update(program=None, adapter=None)
        with self.assertRaisesRegex(ValueError, "generate-missing"):
            prepare(**args)
        self.client.assert_not_called()
        model = self.client.return_value
        model.complete.side_effect = [
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt(COMPATIBLE),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt(CONSISTENT),
            receipt({"case_0": '["b", "a", "b"]', "case_1": "[]"}),
            receipt({"case_1": '["private"]'}),
            receipt({"source": PROGRAM}),
        ]
        report = prepare(**args, generate_missing=True)
        self.assertEqual(report["development_passed"], 1)
        prompts = [json.loads(call.args[0].prompt) for call in model.complete.call_args_list]
        self.assertEqual(prompts[1], {"goal": GOAL})
        self.assertEqual(prompts[2], {"goal": GOAL, "contract": CONTRACT, "inputs": [["one", "one"], []]})
        self.assertNotIn("private", str(prompts[3]))
        self.assertEqual(prompts[5]["development"], {"case_1": {"dimension": "empty", "input": []}})
        self.assertEqual(prompts[6], {"goal": GOAL, "contract": CONTRACT})
        _, _, suite = load_snapshot(load_app_config(report["config"]))
        self.assertIn("private", suite.tasks[1].validation)
        self.assertNotIn("private", str(suite.development))

    def test_user_examples_constrain_reference_and_are_excluded_from_both_splits(self):
        args = self.inputs()
        args["adapter"] = None
        example = [["ana", "ana"], 1]
        extra = BASE.replace('["empty", []]', '["empty", []], ["user", ["ana", "ana"]]')
        adapter = {"source": extra, "contract": CONTRACT, "blocked": "none"}
        model = self.client.return_value
        model.complete.side_effect = [
            receipt({"shape": "integer result"}),
            receipt({**adapter, "source": extra.replace("len(set(data))", "len(data)")}),
            receipt(adapter),
            receipt(COMPATIBLE),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt(CONSISTENT),
            receipt({"case_0": '["ana", "ana"]', "case_1": '["fresh"]'}),
            receipt({"case_0": '["b", "b"]'}),
        ]
        report = prepare(**args, generate_missing=True, examples=[example])
        self.assertIn("User example", model.complete.call_args_list[2].args[0].prompt)
        prepared = Project.read(report["config"])
        self.assertEqual(report["pairs"], 2)
        self.assertIn([*example, None], prepared.snapshot["controls"])
        self.assertNotIn("ana", str(prepared.suite.tasks))
        self.assertIn("fresh", str(prepared.suite.tasks))

    def test_generated_examples_count_repeated_inputs_once_before_pairing(self):
        rows = [["first", {"a": 1, "b": 2}], ["alias", {"b": 2, "a": 1}], ["other", []]]
        self.assertEqual(author._development(rows), [rows[0], rows[2]])
        with self.assertRaisesRegex(ValueError, "two independent"):
            author._development(rows[:2])
        with self.assertRaisesRegex(ValueError, "dimension"):
            author._development([*rows, ["", []]])

    def test_truncated_adapter_restarts_with_a_compact_public_draft(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({}, raw_finish_reason="length"),
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
        ]
        author.author(
            client, "model", self.root, "adapter", author.ADAPTER, {"goal": GOAL}, lambda s: s
        )
        retry = json.loads(client.complete.call_args.args[0].prompt)
        self.assertIn("distinct inputs", retry["instruction"])
        self.assertNotIn("previous_source", retry)

    def test_stalled_generated_code_restarts_without_copying_the_loop(self):
        for role, prompt in (("adapter", author.ADAPTER), ("program", author.PROGRAM)):
            with self.subTest(role=role):
                client = Mock()
                fields = {"contract": CONTRACT, "blocked": "none"} if role == "adapter" else {}
                client.complete.side_effect = [
                    receipt({"source": "while True: pass", **fields}),
                    receipt({"source": BASE if fields else PROGRAM, **fields}),
                ]
                validate = Mock(side_effect=[author.ExecutionFailure("timed out"), "checked"])
                _, result = author.author(
                    client, "model", self.root, role, prompt, {"goal": GOAL}, validate
                )
                self.assertEqual(result, "checked")
                retry = json.loads(client.complete.call_args.args[0].prompt)
                self.assertIn("finite traversal", retry["instruction"])
                self.assertEqual(retry["goal"], GOAL)
                self.assertNotIn("previous_source", retry)
                self.assertEqual(validate.call_count, 2)

    def test_plain_language_marker_does_not_become_an_executable_statement(self):
        code = "python\nimport json\ndef violation(data): return None"
        spec = {**COMPATIBLE, "input_check": code}
        self.assertTrue(author._can_report(spec))
        self.assertEqual(list(author.input_issues("image", spec, GOAL, [["a"]])), [None])
        self.assertEqual(author.source_text("python = 3\nprint(python)"), "python = 3\nprint(python)")

    def test_two_implementations_can_detect_a_bad_model_control(self):
        client = Mock()
        client.complete.return_value = receipt({"source": "def reference(x): return len(set(x))"})
        original, controls, confirmation = author.resolve_controls(
            "image",
            GOAL,
            BASE,
            CONTRACT,
            [[["a", "a"], 2, 1], [[], 0, 1]],
            self.root,
            "model",
            client,
        )
        self.assertEqual(original, BASE)
        self.assertIsNone(confirmation)
        self.assertEqual(controls, [[["a", "a"], 1, 2], [[], 0, 1]])
        self.assertEqual(
            json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL, "contract": CONTRACT}
        )

    def test_blind_reference_can_use_public_entry_point_without_replacing_an_explicit_one(self):
        client = Mock()
        client.complete.return_value = receipt({"source": "def solve(x): return len(set(x))"})
        source, controls, _ = author.resolve_controls(
            "image", GOAL, PROGRAM + "\nreference = solve", CONTRACT,
            [[["a", "a"], 1, 2], [[], 0, 1]], self.root, "model", client,
        )
        self.assertEqual(client.complete.call_count, 1)
        checks.check_controls("image", source, controls)
        both = PROGRAM + "\ndef reference(x): return 99"
        self.assertEqual(author.reference_source(both), both)
        aliased = author.reference_source(PROGRAM + "\nreference = lambda x: 99")
        self.assertEqual(checks.answers("image", aliased, "reference", [[]]), [{"answer": 99}])
        nested = "def other():\n    def solve(x): return 1"
        self.assertEqual(author.reference_source(nested), nested)

    def test_conflicting_controls_cannot_choose_an_arbitrary_third_answer(self):
        client = Mock()
        client.complete.return_value = receipt({"source": "def reference(x): return 3"})
        with self.assertRaises(checks.ControlMismatch):
            author.resolve_controls(
                "image",
                GOAL,
                BASE,
                CONTRACT,
                [[["a", "a"], 2, 1], [[], 0, 1]],
                self.root,
                "model",
                client,
            )

    def test_three_different_generated_answers_require_a_refutation_and_blind_replay(self):
        client = Mock()
        control = [["a", "a"], 8, 0]
        dev = [("repeat", control[0]), ("empty", []), ("more", ["new", "words"])]
        first = receipt({"source": "def reference(x): return len(set(x))"})
        proof = {
            "requirement": "unique words", "finding": "A word contributes once.",
            "invariant": "def violation(p): return 'count' if len(set(p[0])) != p[1] else None",
        }
        other = "def reference(x): return len(dict.fromkeys(x))"
        client.complete.side_effect = [first, receipt({"source": other}), receipt(proof)]
        source, controls, confirmation = author.resolve_controls(
            "image", GOAL, "def reference(x): return len(x)", CONTRACT,
            [control, [[], 0, 1]], self.root, "model", client, development=dev,
        )
        self.assertEqual(confirmation, other)
        checks.check_controls("image", source, controls)
        self.assertEqual(controls[0], [control[0], 1, 8])
        prompts = [json.loads(call.args[0].prompt) for call in client.complete.call_args_list]
        self.assertEqual(prompts[1], {"goal": GOAL})
        self.assertEqual(prompts[2], {"goal": GOAL, "unlabeled_inputs": [control[0]]})
        original = "def reference(x): return len(set(x))"
        keep = self.root / "keep"
        keep.mkdir()
        client.complete.side_effect = [
            receipt({"source": "def reference(x): return len(x)"}),
            receipt({"source": other}), receipt(proof),
        ]
        retained, corrected, confirmation = author.resolve_controls(
            "image", GOAL, original, CONTRACT, [control, [[], 0, 1]], keep,
            "model", client, development=dev,
        )
        self.assertEqual(retained, original)
        self.assertEqual(confirmation, other)
        self.assertEqual(controls, corrected)
        for i, (rule, check) in enumerate((
            ({**proof, "requirement": "unquoted"}, None),
            ({**proof, "invariant": "def violation(p): return 'only one' if p[1]==8 else None"}, None),
            (proof, "def reference(x): return int(bool(x))"),
            (proof, "def reference(x): return len(set(x))"),
            (proof, ""),
        )):
            with self.subTest(index=i):
                path = self.root / str(i)
                path.mkdir()
                client.complete.side_effect = [
                    first, receipt({"source": other if check is None else check}), receipt(rule),
                ]
                with self.assertRaises(checks.ControlMismatch):
                    author.resolve_controls(
                        "image", GOAL, "def reference(x): return len(x)", CONTRACT,
                        [control, [[], 0, 1]], path, "model", client, development=dev,
                    )

    def test_recovered_controls_need_private_agreement_before_generating_a_program(self):
        for stage in ("experiment", "private", "consistent", "repeated", "invalid"):
            with self.subTest(stage=stage):
                args = self.inputs()
                args.update(program=None, adapter=None, output=self.root / stage)
                fold = stage in ("experiment", "private")
                draft = BASE.replace("set(data)", "{w.lower() for w in data}") if fold else BASE
                draw = {
                    "experiment": "['a', 'A'] if seed == 63 else ['test']",
                    "repeated": "['one', 'one']",
                    "invalid": "42",
                }.get(stage, "['test', str(seed)]")
                model = self.client.return_value
                model.complete.reset_mock()
                model.complete.side_effect = [
                    receipt({"source": draft, "contract": CONTRACT, "blocked": "none"}),
                    receipt(COMPATIBLE),
                    receipt({"correct_0": "8", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
                    receipt({"source": "def reference(x): return len(x)"}),
                    receipt({"source": "def reference(x): return len(dict.fromkeys(x))"}),
                    receipt({
                        "requirement": "unique words", "finding": "Count every word once.",
                        "invariant": "def violation(p): return 'count' if len(set(p[0]))!=p[1] else None",
                    }),
                    receipt(CONSISTENT),
                    receipt({"source": f"def generate(seed): return {draw}"}),
                    receipt({"case_0": '["HIDDEN","hidden"]', "case_1": '["private"]'}),
                    receipt({"source": PROGRAM}),
                ]
                if stage != "consistent":
                    message = {
                        "experiment": "diverged", "private": "frozen suite",
                    }.get(stage, "No fresh legal input")
                    with self.assertRaisesRegex(checks.ControlMismatch, message) as caught:
                        prepare(**args, generate_missing=True)
                    self.assertNotIn("hidden", str(caught.exception))
                    self.assertFalse((args["output"] / "runtime.toml").exists())
                    self.assertEqual(model.complete.call_count, 9 if stage == "private" else 8)
                else:
                    self.assertEqual(prepare(**args, generate_missing=True)["pairs"], 2)
                    self.assertEqual(model.complete.call_count, 10)
                prompts = [c.args[0].prompt for c in model.complete.call_args_list]
                self.assertEqual(set(json.loads(prompts[7])), {"goal", "first", "second"})
                self.assertNotIn("hidden", str(prompts))
                self.assertNotIn("private", str(prompts))

    def test_control_recheck_cannot_reverse_other_agreed_answers(self):
        client = Mock()
        client.complete.return_value = receipt({"source": "def reference(x): return 1"})
        with self.assertRaises(checks.ControlMismatch):
            author.resolve_controls(
                "image", GOAL, "def reference(x): return len(x)", CONTRACT,
                [[["a", "a"], 3, 2], [[], 0, 1]], self.root, "model", client,
                development=[("repeat", ["a", "a"]), ("empty", [])],
            )
        self.assertEqual(client.complete.call_count, 2)

    def test_control_error_rechecks_the_calling_convention_without_sharing_inputs(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"source": "def reference(x): import json; return len(json.loads(x))"}),
            receipt({"source": "def reference(x): return len(x)"}),
        ]
        _, controls, _ = author.resolve_controls(
            "image", "Return text length", "def reference(x): return len(x)", "JSON string",
            [["unseen", 2, 0], ["other", 5, 0]], self.root, "model", client,
        )
        self.assertEqual(controls[0][1], 6)
        retry = json.loads(client.complete.call_args.args[0].prompt)
        self.assertIn("decoded the outer JSON", retry["preparation_error"])
        self.assertNotIn("unseen", str(retry))

    def test_replacement_that_only_runs_on_controls_can_be_repaired_without_labels(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"source": "def reference(x): return len(set(x)) if len(x) < 3 else 1/0"}),
            receipt({"source": "def reference(x): return len(set(x))"}),
        ]
        source, controls, _ = author.resolve_controls(
            "image", GOAL, "def reference(x): return len(x)", CONTRACT,
            [[["a", "a"], 1, 2], [[], 0, 1]], self.root, "model", client,
            development=[("repeat", ["unseen", "unseen", "unseen"])],
        )
        checks.check_controls("image", source, controls)
        self.assertEqual(client.complete.call_count, 2)
        prompt = json.loads(client.complete.call_args.args[0].prompt)
        self.assertIn("raised on a public input", prompt["preparation_error"])
        self.assertNotIn("unseen", str(prompt))
        self.assertNotIn("controls", prompt)
        self.assertNotIn("expected", prompt)

    def test_review_repairs_an_observed_contradiction_before_freezing_the_suite(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({
                "answer_check": "One distinct word.", "case": "case_0",
                "assessment": "Duplicate words must count once", "expected": "1",
            }),
            receipt({"source": "def reference(data): return len(set(data))"}),
            receipt(CONSISTENT),
        ]
        repaired, check = author.review_reference(
            "image",
            GOAL,
            "def reference(data): return len(data)",
            CONTRACT,
            [["repeat", ["a", "a"]], ["normal", ["x", "y"]]],
            [[["x"], 1, 2], [[], 0, 1]],
            self.root,
            "model",
            client,
        )
        self.assertIsNone(check)
        self.assertEqual(checks.answers("image", repaired, "reference", [["new", "new"]]), [{"answer": 1}])
        first, repair, second = [json.loads(c.args[0].prompt) for c in client.complete.call_args_list]
        self.assertEqual(first["observations"]["case_0"]["output"], 2)
        fields = list(client.complete.call_args_list[0].args[0].response_schema["properties"])
        for order in (fields, sorted(fields)):
            self.assertEqual(order[:2], ["answer_check", "assessment"])
        self.assertEqual(second["observations"]["case_0"]["output"], 1)
        self.assertEqual(first["observations"]["case_0"]["input"], second["observations"]["case_0"]["input"])
        self.assertEqual(repair, {"goal": GOAL, "contract": CONTRACT})

    def test_three_incompatible_public_answers_need_a_blind_check_and_disproof(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({**CONSISTENT, "case": "case_0", "assessment": "Wrong count", "expected": "3"}),
            receipt({"source": "def reference(data): return len(set(data))"}),
            receipt({"source": "def reference(data): return len(dict.fromkeys(data))"}),
            receipt({
                "requirement": "unique words", "finding": "A repeated word counts once.",
                "invariant": "def violation(p): return 'wrong' if len(set(p[0]))!=p[1] else None",
            }),
        ]
        repaired, check = author.review_reference(
            "image", GOAL, "def reference(data): return len(data)", CONTRACT,
            [["repeat", ["a", "a"]], ["empty", []]], [[[], 0, 1]],
            self.root, "model", client,
        )
        self.assertIn("len(set(data))", repaired)
        self.assertIn("dict.fromkeys", check)
        calls = client.complete.call_args_list
        self.assertEqual(json.loads(calls[2].args[0].prompt), {"goal": GOAL})
        self.assertEqual(json.loads(calls[3].args[0].prompt), {
            "goal": GOAL, "unlabeled_inputs": [["a", "a"]],
        })

    def test_incomplete_review_is_not_assent_and_only_retries_the_format_once(self):
        for key, objection, expected in (("", "", ""), ("none", "", "0"), ("none", "wrong", "")):
            with self.subTest(key=key, objection=objection, expected=expected):
                client = Mock()
                client.complete.return_value = receipt({
                    "answer_check": "Two identical strings.", "case": key,
                    "assessment": objection, "expected": expected,
                })
                with (
                    tempfile.TemporaryDirectory() as folder,
                    self.assertRaisesRegex(ValueError, "No usable public reference review"),
                ):
                    author.review_reference(
                        "image", GOAL, "def reference(data): return len(set(data))", CONTRACT,
                        [["repeat", ["a", "a"]], ["empty", []]], [[[], 0, 1]],
                        Path(folder), "model", client,
                    )
                self.assertEqual(client.complete.call_count, 2)
                self.assertEqual(*[call.args[0].prompt for call in client.complete.call_args_list])

    def test_review_cannot_override_a_matching_independent_implementation(self):
        client = Mock()
        base = "def reference(data): return len(set(data))"
        client.complete.side_effect = [
            receipt({**CONSISTENT, "case": "case_0", "assessment": "Count all words", "expected": "2"}),
            receipt({"source": "def reference(data): return len(dict.fromkeys(data))"}),
        ]
        checked, check = author.review_reference(
            "image",
            GOAL,
            base,
            CONTRACT,
            [["repeat", ["a", "a"]], ["empty", []]],
            [[[], 0, 1]],
            self.root,
            "model",
            client,
        )
        self.assertEqual(checked, base)
        self.assertIsNone(check)
        self.assertEqual(
            json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL, "contract": CONTRACT}
        )

    def test_generated_starter_must_run_on_every_public_input_but_can_be_wrong(self):
        args = self.inputs()
        args["program"] = None
        broken = "def solve(data): return len(data[0])"
        client = self.client.return_value
        client.complete.side_effect = [receipt({"source": broken}), receipt({"source": PROGRAM})]
        report = prepare(**args, generate_missing=True)
        self.assertEqual(report["development_passed"], 1)
        self.assertEqual(client.complete.call_count, 2)
        request = json.loads(client.complete.call_args.args[0].prompt)
        self.assertIn("IndexError", request["preparation_error"])
        self.assertEqual(request["previous_source"], broken)
        self.assertEqual(set(request), {"goal", "contract", "previous_source", "preparation_error"})

    def test_supplied_partial_program_stays_available_to_rsi(self):
        args = self.inputs()
        broken = "def solve(data): return len(set(data)) if data else 1 / 0"
        args["program"].write_text(broken)
        report = prepare(**args, generate_missing=True)
        self.client.assert_not_called()
        self.assertEqual(report["development_passed"], 1)
        self.assertEqual(args["program"].read_text(), broken)

    def test_only_missing_program_is_generated(self):
        args = self.inputs()
        args["program"] = None
        self.client.return_value.complete.return_value = receipt({"source": PROGRAM})
        prepare(**args, generate_missing=True)
        self.client.return_value.complete.assert_called_once()
        prompt = self.client.return_value.complete.call_args.args[0].prompt
        self.assertEqual(json.loads(prompt), {"goal": GOAL, "contract": CONTRACT})

    def test_unparseable_prediction_requires_independent_confirmation(self):
        base = "def reference(data): return data.upper()"
        client = Mock()
        report = receipt({
            **CONSISTENT, "case": "case_0", "assessment": "Incorrect casing", "expected": "ABC"
        })
        client.complete.side_effect = [report, receipt({"source": base})]
        args = (
            "image", "Convert to uppercase", base, "Text in and out",
            [["letters", "abc"], ["digits", "123"]], [["1", "1", "2"]],
            self.root, "model", client,
        )
        self.assertEqual(author.review_reference(*args), (base, None))
        other = self.root / "disagree"
        other.mkdir()
        client.complete.side_effect = [report, receipt({"source": "def reference(data): return data"})]
        with self.assertRaisesRegex(ValueError, "reviewer supplied invalid JSON"):
            author.review_reference(*args[:6], other, "model", client)

    def test_program_is_preserved_when_adapter_missing(self):
        args = self.inputs()
        args["adapter"] = None
        self.client.return_value.complete.side_effect = [
            receipt({"shape": "integer result"}),
            receipt({}, raw_finish_reason="length"),
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt(COMPATIBLE),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt(CONSISTENT),
            receipt({"case_0": '["a","a","a"]', "case_1": '["b"]'}),
        ]
        report = prepare(**args, generate_missing=True)
        prompts = [json.loads(c.args[0].prompt) for c in self.client.return_value.complete.call_args_list]
        self.assertEqual(prompts[0]["supplied_program"], PROGRAM)
        self.assertEqual(prompts[1], {"goal": GOAL, "shape": "integer result"})
        self.assertNotIn(PROGRAM, json.dumps(prompts[1:]))
        self.assertEqual(report["development_passed"], 1)
        self.assertEqual((args["output"] / "program" / ENTRY).read_text(), PROGRAM)
        prepared = Project.read(report["config"])
        version = prepared.fork(self.root / "version", PROGRAM, prepared.binding, prepared.suite)
        self.assertEqual(resolve_mode("auto", version.snapshot), "both")

    def test_wrong_interface_is_repaired_before_authoring_controls(self):
        args = self.inputs()
        args.update(goal="Count distinct words. Input is an array of strings.", adapter=None)
        wrapped = BASE.replace("set(data)", "set(data['items'])").replace(
            '["one", "one"]', '{"items": ["one", "one"]}'
        ).replace('["empty", []]', '["empty", {"items": []}]')
        client = self.client.return_value
        client.complete.side_effect = [
            receipt({"shape": ""}),
            receipt({"source": wrapped, "contract": "Object with items", "blocked": "none"}),
            receipt({
                **COMPATIBLE, "input_quote": "an array of strings",
                "input_check": "def violation(x): return None if isinstance(x,list) else 'an array of strings'",
            }),
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt(CONSISTENT),
            receipt({"case_0": '["a","a","a"]', "case_1": '["b"]'}),
        ]
        report = prepare(**args, generate_missing=True)
        prompts = [json.loads(c.args[0].prompt) for c in client.complete.call_args_list[1:]]
        self.assertEqual(prompts[0], {"goal": args["goal"]})
        self.assertEqual(prompts[1], {"goal": args["goal"]})
        self.assertIn("observed object", prompts[2]["preparation_error"])
        self.assertNotIn("previous_source", prompts[2])
        self.assertIn("inputs", prompts[3])
        self.assertEqual(report["contract"], CONTRACT)

    def test_bad_argument_gets_a_grounded_type_correction_even_if_reference_crashes(self):
        wrapped = BASE.replace("set(data)", "set(data[:])").replace(
            '["one", "one"]', '{"payload": ["one", "one"]}'
        )
        client = Mock()
        client.complete.side_effect = [
            receipt({"shape": ""}),
            receipt({"source": wrapped, "contract": CONTRACT, "blocked": "none"}),
            receipt(COMPATIBLE),
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt(CONSISTENT),
            receipt({"case_0": '["a","a","a"]', "case_1": '["b"]'}),
        ]
        author.prepare_inputs("image", GOAL, PROGRAM, None, self.root, "model", client)
        prompts = [json.loads(c.args[0].prompt) for c in client.complete.call_args_list]
        self.assertEqual(prompts[2], {"goal": GOAL})
        self.assertIn("observed object", prompts[3]["preparation_error"])
        self.assertNotIn("previous_source", prompts[3])
        self.assertNotIn("payload", str(prompts[3]))
        self.assertEqual(len(prompts), 7)

    def test_interface_review_ignores_unquoted_assumptions_and_checks_actual_output(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({
                **COMPATIBLE, "input_type": "object", "input_quote": "assumed wrapper",
                "output_type": "boolean", "output_quote": "boolean result",
            }),
            receipt({
                "input_type": "any", "input_quote": "",
                "output_type": "any", "output_quote": "",
            }),
        ]
        args = (client, "model", self.root, "Return a boolean result", [("test", ["x"])])
        author.review_interface(*args, [{"answer": True}], image="image")
        with self.assertRaisesRegex(ValueError, "output must be boolean, observed number"):
            author.review_interface(*args, [{"answer": 1}], image="image")
        self.assertEqual(client.complete.call_count, 2)

    def test_missing_type_citation_gets_one_goal_only_review(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({**COMPATIBLE, "input_quote": ""}),
            receipt({
                "input_type": "array", "input_quote": "a list",
                "output_type": "any", "output_quote": "",
            }),
        ]
        values = [{"wrapper": ["word"]}]
        spec = author.interface_spec(
            client, "model", self.root, GOAL, proposed_inputs=values
        )
        self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL})
        issue, = author.interface_issues("image", spec, GOAL, values, [{"answer": 1}])
        self.assertIn("input must be array, observed object", issue)

    def test_unreadable_interface_is_redrafted_once_without_proposed_data(self):
        for succeeds in (True, False):
            folder = self.root / str(succeeds)
            folder.mkdir()
            client = Mock()
            truncated = receipt({}, raw_finish_reason="length")
            client.complete.side_effect = [truncated, receipt(COMPATIBLE) if succeeds else truncated]
            if succeeds:
                spec = author.interface_spec(client, "model", folder, GOAL, proposed_inputs=[["x"]])
                self.assertEqual(spec, COMPATIBLE)
            else:
                with self.assertRaises(InvalidResponse):
                    author.interface_spec(client, "model", folder, GOAL)
            self.assertEqual(client.complete.call_count, 2)
            self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL})
            self.assertTrue((folder / "interface-retry.json").is_file())

    def test_confirmation_rechecks_a_misread_argument_without_disclosing_probes(self):
        wrong = {
            **COMPATIBLE, "input_type": "object",
            "input_check": "def violation(data): return data['input']",
        }
        corrected = {k: v for k, v in COMPATIBLE.items() if not k.startswith("output_")}
        for i, changes in enumerate((
            {}, {"input_type": "object"}, {"input_type": "any"}, {"input_quote": "assumed"},
        )):
            folder = self.root / str(i)
            folder.mkdir()
            client = Mock()
            client.complete.side_effect = [receipt(wrong), receipt({**corrected, **changes})]
            args = (client, "model", folder, GOAL)
            if changes:
                with self.assertRaisesRegex(InvalidResponse, "input type conflict"):
                    author.interface_spec(*args, image="image", local_probes=[["unseen"]])
            else:
                spec = author.interface_spec(*args, image="image", local_probes=[["unseen"]])
                self.assertEqual(spec, COMPATIBLE)
            self.assertEqual(client.complete.call_count, 2)
            self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL})

    def test_repeated_invalid_type_citation_never_authorizes_an_interface(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({**COMPATIBLE, "input_quote": ""}),
            receipt({
                "input_type": "string", "input_quote": "unrelated text",
                "output_type": "any", "output_quote": "",
            }),
        ]
        with self.assertRaisesRegex(InvalidResponse, "Unverified input type"):
            author.interface_spec(client, "model", self.root, GOAL)
        self.assertEqual(client.complete.call_count, 2)

    def test_malformed_input_check_is_repaired_without_example_or_answer_feedback(self):
        for index, code in enumerate(("", "def violation(data): pass\ninvalid text", "x = 1")):
            folder = self.root / str(index)
            folder.mkdir()
            client = Mock()
            client.complete.side_effect = [
                receipt({**COMPATIBLE, "input_check": code}),
                receipt({"input_check": "def violation(data): return None", "preconditions": ""}),
            ]
            spec = author.interface_spec(
                client, "model", folder, GOAL, proposed_inputs=[["sample"]]
            )
            self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL})
            self.assertEqual(spec["input_type"], "array")
            self.assertEqual(list(author.input_issues("image", spec, GOAL, [["sample"]])), [None])

    def test_public_checker_repair_never_retries_a_verdict_or_uses_wrong_types(self):
        code = "def violation(data): return 'a list' if data[0] else None"
        for i, values in enumerate(([["x"]], [[], ["x"]], [0])):
            folder = self.root / str(i)
            folder.mkdir()
            client = Mock()
            client.complete.side_effect = [receipt({**COMPATIBLE, "input_check": code})]
            spec = author.interface_spec(
                client, "model", folder, GOAL, proposed_inputs=values, image="image"
            )
            self.assertEqual(spec["input_check"], code)
            self.assertEqual(client.complete.call_count, 1)

    def test_sandbox_outage_does_not_trigger_a_checker_rewrite(self):
        self.client.complete.return_value = receipt(COMPATIBLE)
        with (
            patch.object(author, "answers", side_effect=ValueError("sandbox unavailable")),
            self.assertRaisesRegex(ValueError, "sandbox unavailable"),
        ):
            author.interface_spec(
                self.client, "model", self.root, GOAL, proposed_inputs=[[]], image="image"
            )
        self.assertEqual(self.client.complete.call_count, 1)

    def test_public_checker_still_crashing_after_repair_fails_closed(self):
        broken = {"input_check": "def violation(x): return 1 / 0", "preconditions": ""}
        self.client.complete.side_effect = [receipt({**COMPATIBLE, **broken}), receipt(broken)]
        with self.assertRaisesRegex(InvalidResponse, "still unusable"):
            author.interface_spec(
                self.client, "model", self.root, GOAL, proposed_inputs=[["a"]], image="image"
            )
        self.assertEqual(self.client.complete.call_count, 2)
        self.assertEqual(json.loads(self.client.complete.call_args.args[0].prompt), {"goal": GOAL})

    def test_unreadable_domain_repair_uses_the_syntax_attempt_without_examples(self):
        truncated = receipt({}, raw_finish_reason="length")
        blank = receipt({"preconditions": "", "input_check": "   "})
        valid = COMPATIBLE["input_check"]
        for i, (draft, code) in enumerate((
            (truncated, valid), (blank, valid), (truncated, "def violation(data)"),
        )):
            folder = self.root / str(i)
            folder.mkdir()
            client = Mock()
            client.complete.side_effect = [
                receipt({**COMPATIBLE, "input_check": ""}),
                draft,
                receipt({"preconditions": "", "input_check": code}),
            ]
            args = client, "model", folder, GOAL
            if code != valid:
                with self.assertRaisesRegex(InvalidResponse, "still unusable"):
                    author.interface_spec(*args, proposed_inputs=[["sample"]])
            else:
                spec = author.interface_spec(*args, proposed_inputs=[["sample"]])
                self.assertEqual(spec, COMPATIBLE)
            self.assertEqual(client.complete.call_count, 3)
            final = client.complete.call_args.args[0]
            self.assertEqual(json.loads(final.prompt), {"goal": GOAL})
            self.assertEqual(final.system, author.COMPACT_DOMAIN)
            self.assertFalse((folder / "input-syntax.json").exists())

    def test_input_syntax_feedback_only_uses_goal_only_draft_once(self):
        draft = "def violation(data)\n    return 'a list' if not isinstance(data, list) else None"
        valid = draft.replace("data)", "data):")
        prose = "Preconditions:\nThe input must be a list."
        for i, (broken, source) in enumerate((
            (draft, valid),
            (prose, valid),
            (draft, draft),
            (draft, "def violation(data): return None"),
            (prose, "def input_check(data): return 'a list'"),
            (prose, "def violation(data): return True"),
        )):
            folder = self.root / f"parser-{i}"
            folder.mkdir()
            client = Mock()
            client.complete.side_effect = [
                receipt({**COMPATIBLE, "input_check": "# original draft"}),
                receipt({"preconditions": "a list", "input_check": broken}),
                receipt({"input_check": source}),
            ]

            def build(client=client, folder=folder):
                return author.interface_spec(
                    client, "model", folder, GOAL, proposed_inputs=[["sample"]]
                )

            if source == valid:
                self.assertEqual(build()["input_check"], source)
                self.assertEqual(build()["preconditions"], "a list")
            else:
                with self.assertRaisesRegex(InvalidResponse, "still unusable"):
                    build()
            self.assertEqual(client.complete.call_count, 3)
            request = json.loads(client.complete.call_args.args[0].prompt)
            self.assertEqual(set(request), {"goal", "draft", "diagnostic"})
            self.assertEqual(request["draft"], broken)
            self.assertTrue(request["diagnostic"])
            self.assertNotIn("sample", str(request))

    def test_interface_review_dispatch_error_never_redrafts(self):
        args = self.inputs()
        args.update(program=None, adapter=None)
        client = self.client.return_value
        client.complete.side_effect = [
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            DispatchError("unresolved"),
        ]
        with self.assertRaises(DispatchError):
            prepare(**args, generate_missing=True)
        self.assertEqual(client.complete.call_count, 2)

    def test_last_generated_draft_can_repair_only_invalid_public_inputs(self):
        goal = "Count unique words in a list of at least one word."
        spec = {
            **COMPATIBLE,
            "preconditions": "at least one word",
            "input_check": "def violation(data): return None if data else 'at least one word'",
        }
        draft = receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"})
        for i, (answer, error) in enumerate((
            ('["one", "one"]', "distinct legal inputs"),
            ("case['input'][0]", "Every call"),
            ("[]", "distinct legal inputs"),
            ('["more", "words"]', None),
        )):
            with self.subTest(answer=answer):
                folder = self.root / str(i)
                folder.mkdir()
                client = Mock()
                variant = receipt({"source": f"def variant(case): return {answer}"})
                client.complete.side_effect = [
                    receipt({"shape": ""}), draft, receipt(spec),
                    receipt({"requirement": "", "negative": "", "input_check": ""}),
                    draft, draft, *([variant] * (3 if error else 1)),
                    receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "2", "wrong_1": "1"}),
                    receipt(CONSISTENT),
                    receipt({"case_0": '["other","other"]', "case_1": '["a","b"]'}),
                ]
                args = ("image", goal, PROGRAM, None, folder, "model", client)
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        author.prepare_inputs(*args)
                    self.assertEqual(client.complete.call_count, 9)
                    continue
                _, source, _, suite, _, _ = author.prepare_inputs(*args)
                self.assertEqual(len(suite.development), 2)
                _, dev = run_fixture("image", source, "development")
                self.assertEqual(dev, [["repeat", ["one", "one"]], ["empty", ["more", "words"]]])
                data = json.loads(client.complete.call_args_list[6].args[0].prompt)
                self.assertEqual(data["development"], {"case_1": {"dimension": "empty", "input": []}})
                self.assertNotIn("expected", data)
                self.assertNotIn("reference", data)

    def test_uncited_check_cannot_certify_a_generated_public_input_or_invent_a_rule(self):
        spec = dict(
            COMPATIBLE,
            input_check="def violation(x): return 'invented reason' if not x else None",
        )
        dev = [["empty", []], ["other", ["x"]]]
        results = [{"answer": 0}, {"answer": 1}]
        client = Mock()
        client.complete.return_value = receipt({"source": "def variant(case): return ['y']"})
        with self.assertRaisesRegex(author.InterfaceConflict, "did not clear") as error:
            author.review_interface(
                client, "model", self.root, GOAL, dev, results, image="image", spec=spec,
            )
        self.assertNotIn("invented reason", str(error.exception))
        updated = author._repair_inputs(
            client, "model", self.root, "image", GOAL, spec, dev, results,
        )
        self.assertEqual(updated, [["empty", ["y"]], dev[1]])
        prompt = json.loads(client.complete.call_args.args[0].prompt)
        self.assertEqual(prompt["development"], {"case_0": {"dimension": "empty", "input": []}})
        self.assertNotIn("invented reason", str(prompt))
        self.assertNotIn("expected", prompt)
        self.assertIs(
            author.review_interface(
                client, "model", self.root, GOAL, updated, [{"answer": 1}] * 2,
                image="image", spec=spec,
            ),
            spec,
        )
        self.assertEqual(client.complete.call_count, 1)

    def test_repair_only_discards_an_extra_envelope_delimiter_after_complete_source(self):
        code = "def variant(case):\n    return {\n        'words': case['input']\n    }\n"
        self.assertEqual(author.source_text(code), code)
        self.assertEqual(author.source_text(code + "}"), code)
        self.assertEqual(author.source_text("def broken(:\n}"), "def broken(:\n}")

    def test_unsupported_public_objection_gets_a_blind_check_before_losing_coverage(self):
        goal = "Count unique words in a list. Ignore empty entries."
        client = Mock()
        client.complete.side_effect = [
            receipt(dict(COMPATIBLE, input_check=(
                "def violation(x): return 'invented restriction' if '' in x else None"
            ))),
            receipt({"preconditions": "a list", "input_check": (
                "def violation(x): return None if isinstance(x, list) else 'a list'"
            )}),
        ]
        accepted = author.review_interface(
            client, "model", self.root, goal, [["blank", [""]], ["other", ["a"]]],
            [{"answer": 0}, {"answer": 1}], image="image",
        )
        self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": goal})
        self.assertNotIn("invented", accepted["input_check"])
        self.assertEqual(client.complete.call_count, 2)

    def test_blind_domain_repair_must_clear_the_entire_public_suite(self):
        client = Mock()
        client.complete.side_effect = [
            receipt(dict(COMPATIBLE, input_check=(
                "def violation(x): return 'unsupported' if not x else None"
            ))),
            receipt({"preconditions": "a list", "input_check": (
                "def violation(x): return None if not x else 'unsupported'"
            )}),
        ]
        with self.assertRaises(author.InterfaceConflict):
            author.review_interface(
                client, "model", self.root, GOAL, [["empty", []], ["one", ["a"]]],
                [{"answer": 0}, {"answer": 1}], image="image",
            )
        self.assertEqual(client.complete.call_count, 2)

    def test_public_repair_transforms_only_invalid_native_arguments(self):
        goal = "Input is an object. Counts are positive."
        spec = {
            **COMPATIBLE, "input_type": "object", "input_quote": "an object",
            "input_check": (
                "def violation(d): return 'Counts are positive' if d['n'] < 1 else None"
            ),
        }
        cases = [
            ["zero", {"n": 0, "label": "123"}],
            ["other", {"n": 5, "label": "unrelated"}],
            ["negative", {"n": -1, "label": "null"}],
        ]
        client = Mock()
        client.complete.side_effect = [
            receipt({"source": "variant(case)"}),
            receipt({"source": """
def variant(case):
    data = case['input']
    if data['n'] == 0:
        data['n'] = 1
    return data
"""}),
            receipt({"source": """
def variant(case):
    data = case['input']
    data['n'] = abs(data['n'])
    return data
"""}),
        ]
        repaired = author._repair_inputs(
            client, "model", self.root, "image", goal, spec, cases, [{"answer": 42}] * 3
        )
        self.assertEqual(repaired, [
            ["zero", {"n": 1, "label": "123"}], cases[1], ["negative", {"n": 1, "label": "null"}],
        ])
        self.assertEqual(cases[0][1]["n"], 0)
        self.assertEqual(client.complete.call_count, 3)
        feedback = json.loads(client.complete.call_args.args[0].prompt)["preparation_error"]
        self.assertIn("case_2", feedback)
        self.assertNotIn("case_0", feedback)
        for call in client.complete.call_args_list:
            self.assertNotIn("unrelated", call.args[0].prompt)
            self.assertNotIn("42", call.args[0].prompt)

    def test_private_example_must_meet_independent_preconditions(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"case_0": '["reject"]', "case_1": '["keep","pair"]'}),
            receipt({"case_0": '["first","second"]'}),
        ]
        goal = "Count unique words in a list of at least two words"
        spec = {
            **COMPATIBLE,
            "input_check": (
                "```python\ndef violation(data):\n"
                "    return 'at least two words' if len(data)<2 else None\n```"
            ),
        }
        examples = [["repeat", ["x", "x"]], ["distinct", ["a", "b"]]]
        source = author.pair_cases(
            "image", goal, BASE, CONTRACT, examples, self.root, "model", client, spec=spec
        )
        _, pairs, _ = run_fixture("image", source + "\nCONTRACT='words'", "design")
        self.assertEqual([x[2] for x in pairs], [["first", "second"], ["keep", "pair"]])
        retry = json.loads(client.complete.call_args.args[0].prompt)
        self.assertEqual(list(retry["development"]), ["case_0"])
        self.assertIn("at least two words", retry["errors"]["case_0"])
        self.assertNotIn("keep", json.dumps(retry))

    def test_uncited_objection_to_generated_comparison_requires_a_fresh_input(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"case_0": '["private","private","private"]'}),
            receipt({"case_0": '["kept","kept"]'}),
        ]
        spec = {
            **COMPATIBLE,
            "input_check": "def violation(x): return 'too long' if len(x) > 2 else None",
        }
        source = author.pair_cases(
            "image", GOAL, BASE, CONTRACT, [["repeat", ["x", "x"]]],
            self.root, "model", client, spec=spec,
        )
        self.assertIn("kept", source)
        self.assertNotIn("private", source)
        retry = client.complete.call_args.args[0].prompt
        self.assertNotIn("private", retry)
        self.assertNotIn("too long", retry)

    def test_private_generation_can_transform_only_missing_examples_in_the_sandbox(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"case_0": "broken", "case_1": '["hidden","pair"]'}),
            receipt({"case_0": "broken"}),
            receipt({"case_0": "['broken']"}),
            receipt({"source": "def variant(case): return case['input']"}),
            receipt({"source": "def variant(case): return 'wrong type'"}),
            receipt({"source": "def variant(case): return case['input'] * 2"}),
        ]
        examples = [["repeat", ["x", "x"]], ["distinct", ["a", "b"]]]
        source = author.pair_cases(
            "image", GOAL, BASE, CONTRACT, examples, self.root, "model", client,
            spec=COMPATIBLE,
        )
        _, pairs, _ = run_fixture("image", source + "\nCONTRACT='words'", "design")
        self.assertEqual([x[2] for x in pairs], [["x"] * 4, ["hidden", "pair"]])
        for call in client.complete.call_args_list[3:]:
            payload = json.loads(call.args[0].prompt)
            self.assertEqual(list(payload["development"]), ["case_0"])
            self.assertEqual(payload["public_inputs"], [["x", "x"], ["a", "b"]])
            self.assertNotIn("hidden", str(payload))
            self.assertNotIn("reference", str(payload))

    def test_seeded_alternatives_preserve_scarce_inputs_and_never_add_extra_cases(self):
        client = Mock()
        client.complete.side_effect = [
            *[receipt({"case_0": "broken", "case_1": "broken"}) for _ in range(3)],
            receipt({"source": """
def variant(case):
    if case["dimension"] == "repeat":
        return ["same", "same"]
    return [["same", "same"], ["reserved"], [], ["two", "words"]][case["seed"]]
"""}),
        ]
        spec = dict(COMPATIBLE, input_check="def violation(x): return None if x else 'nonempty'")
        source = author.pair_cases(
            "image", GOAL + " (nonempty)", BASE, CONTRACT,
            [["any", ["a"]], ["repeat", ["b", "b"]]], self.root, "model", client,
            spec=spec, reserved={'["reserved"]'},
        )
        _, pairs, _ = run_fixture("image", source + "\nCONTRACT='words'", "design")
        self.assertEqual([p[2] for p in pairs], [["two", "words"], ["same", "same"]])
        self.assertEqual(client.complete.call_count, 4)

    def test_transform_retries_keep_distinct_successes_without_sending_them_back(self):
        client = Mock()
        client.complete.side_effect = [
            *[receipt({"case_0": "broken", "case_1": "broken"}) for _ in range(3)],
            receipt({"source": "def variant(case): return ['shared']"}),
            receipt({"source": """
def variant(case):
    if case['dimension'] == 'repeat':
        return ['new', 'new']
    return case['input']
"""}),
        ]
        source = author.pair_cases(
            "image", GOAL, BASE, CONTRACT, [["one", ["a"]], ["repeat", ["b", "b"]]],
            self.root, "model", client, spec=COMPATIBLE,
        )
        _, pairs, _ = run_fixture("image", source + "\nCONTRACT='words'", "design")
        self.assertEqual([p[2] for p in pairs], [["shared"], ["new", "new"]])
        self.assertNotIn("shared", client.complete.call_args.args[0].prompt)

    def test_variant_input_field_is_decoded_before_duplicate_and_domain_checks(self):
        client = Mock()
        client.complete.side_effect = [
            *[receipt({"case_0": "broken"}) for _ in range(3)],
            receipt({"source": "def variant(case): return {'input': case['input']}"}),
            receipt({"source": "def variant(case): return {'input': []}"}),
            receipt({"source": "def variant(case): return {'input': case['input'] * 2}"}),
        ]
        spec = dict(
            COMPATIBLE, input_check="def violation(x): return None if x else 'nonempty'",
        )
        source = author.pair_cases(
            "image", GOAL + " (nonempty)", BASE, CONTRACT, [["repeat", ["x", "x"]]],
            self.root, "model", client, spec=spec,
        )
        _, pairs, _ = run_fixture("image", source + "\nCONTRACT='words'", "design")
        self.assertEqual(pairs, [["repeat", ["x", "x"], ["x"] * 4]])
        self.assertEqual(client.complete.call_count, 6)

    def test_variant_does_not_guess_when_an_input_field_is_part_of_the_value(self):
        example = {"case_0": {"dimension": "words", "input": ["x"]}}
        wrapped = {"input": ["y"]}
        for spec, value in (
            (None, wrapped),
            (dict(COMPATIBLE, input_type="any"), wrapped),
            (dict(COMPATIBLE, input_type="object"), wrapped),
            (dict(COMPATIBLE, input_quote="uncited"), wrapped),
            (COMPATIBLE, {"input": wrapped}),
            (COMPATIBLE, {"input": ["y"], "label": 1}),
        ):
            with self.subTest(spec=spec, value=value), tempfile.TemporaryDirectory() as folder:
                self.client.complete.return_value = receipt({
                    "source": f"def variant(case): return {value!r}",
                })
                rows = author.transform_cases(
                    self.client, "model", Path(folder), "image", {"goal": GOAL}, example,
                    spec=spec,
                )
                self.assertEqual(rows[0]["answer"], value)

    def test_input_check_cannot_invent_constraints(self):
        spec = {
            **COMPATIBLE,
            "input_check": "def violation(data): return 'must be sorted' if data else 1/0",
        }
        issues = list(author.interface_issues(
            "image", spec, GOAL, [["z", "a"], []], [{"answer": 2}, {"answer": 0}]
        ))
        self.assertIsNone(issues[0])
        self.assertIn("could not evaluate", issues[1])

    def test_public_recheck_needs_a_quote_and_an_executable_negative_control(self):
        goal = "Count entries in a list. Their sum must be positive. Entries may be negative."
        spec = dict(
            COMPATIBLE,
            input_check="def violation(x): return 'sum must be positive' if min(x)<=0 else None",
        )
        revised = "def violation(x): return 'sum must be positive' if sum(x)<=0 else None"
        fix = {
            "requirement": "Entries may be negative",
            "negative": "[-3, 2]",
            "input_check": revised,
        }
        dev = [["cancellation", [-1, 2]], ["positive", [1]]]
        results = [{"answer": 2}, {"answer": 1}]
        for i, changes in enumerate([
            {"requirement": "invented"},
            {"negative": "42"},
            {"negative": "[1]"},
            {"input_check": "def violation(x): return None"},
            {"input_check": "def violation(x): return 'positive' if sum(x)<=1 else None"},
            {"input_check": (
                "def violation(x): return 'positive' if sum(x)<0 else 'uncited' if sum(x)==1 else None"
            )},
            {},
        ]):
            with self.subTest(changes=changes):
                folder = self.root / str(i)
                folder.mkdir()
                client = Mock()
                client.complete.side_effect = [receipt(spec), receipt(fix | changes)]
                args = (client, "model", folder, goal, dev, results)
                if changes:
                    with self.assertRaises(author.InterfaceConflict):
                        author.review_interface(*args, image="image")
                else:
                    accepted = author.review_interface(*args, image="image")
                    self.assertEqual(accepted["input_check"], revised)
                    with self.assertRaises(author.InterfaceConflict):
                        author.review_interface(
                            client, "model", folder, goal, [["invalid", [-3, 2]]],
                            [{"answer": 2}], image="image", spec=accepted,
                        )
                self.assertEqual(client.complete.call_count, 2)
                request = json.loads(client.complete.call_args.args[0].prompt)
                self.assertEqual(set(request), {"input", "goal", "issue", "input_check"})
                self.assertEqual(request["input"], [-1, 2])

    def test_invalid_cached_review_does_not_retry_adapter_generation(self):
        args = self.inputs()
        args.update(program=None, adapter=None)
        client = self.client.return_value
        client.complete.side_effect = [
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt({}, raw_finish_reason="length"),
            receipt({}, raw_finish_reason="length"),
        ]
        with self.assertRaises(InvalidResponse):
            prepare(**args, generate_missing=True)
        self.assertEqual(client.complete.call_count, 3)
        self.assertEqual(json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL})

    def test_unresolved_goal_reports_a_question_without_freezing_an_invented_target(self):
        args = self.inputs()
        args.update(program=None, adapter=None)
        question = "For two tied entries, do both win or just the first one?"
        client = self.client.return_value
        client.complete.return_value = receipt({
            "source": "", "blocked": "clarify", "contract": question,
        })
        with self.assertRaisesRegex(ValueError, "Clarification needed"):
            prepare(**args, generate_missing=True)
        saved = args["output"] / "evaluation" / "clarification.json"
        self.assertEqual(json.loads(saved.read_text()), {"question": question})
        self.assertFalse((args["output"] / "prepared.json").exists())
        client.complete.assert_called_once()

    def test_no_handoff_for_missing_resources(self):
        args = self.inputs()
        args.update(program=None, adapter=None)
        model = self.client.return_value
        model.complete.return_value = receipt({"source": "", "contract": "", "blocked": "no user dataset"})
        with self.assertRaisesRegex(ValueError, "no user dataset"):
            prepare(**args, generate_missing=True)
        self.assertFalse((args["output"] / "prepared.json").exists())
        model.complete.assert_called_once()

    def test_edited_artifacts_cannot_reuse_smoke_results(self):
        args = self.inputs()
        config = load_app_config(prepare(**args)["config"])
        for name in ["program/" + ENTRY, "evaluation/adapter.py", "evaluation/snapshot.json"]:
            path = args["output"] / name
            initial = path.read_text()
            path.write_text("{}" if path.suffix == ".json" else "# changed")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                load_snapshot(config)
            path.write_text(initial)

    def test_malformed_or_overlapping_evaluation_fails_closed(self):
        for broken, problem in [
            (ADAPTER.replace('["private"]', '["one", "one"]'), "duplicate"),
            (ADAPTER.replace("1, 2]", "1, 1]"), "identical"),
            (ADAPTER.replace("1, 2]", "0, 2]"), "disagrees"),
            (ADAPTER + "\ndef tasks(): return []", "nonempty"),
            (ADAPTER + "\ndef controls(): return []", "nonempty"),
            (ADAPTER.replace("len(set(data))", "1 // 0"), "disagrees"),
        ]:
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                checks.design("image", GOAL, broken)
        self.assertFalse(checks.matches({"answer": True}, 1))
        self.assertFalse(checks.matches({"error": "exception"}, None))

    def test_receipts_do_not_repeat_spend_or_change_request_on_resume(self):
        model = Mock()
        model.complete.return_value = receipt({"source": PROGRAM})
        path = self.root / "worker.json"
        args = (model, "model", path, "instruction", {}, ("source",))
        path.with_suffix(".pending").touch()
        with self.assertRaisesRegex(ValueError, "unresolved"):
            ask(*args)
        model.complete.assert_not_called()
        path.with_suffix(".pending").unlink()
        self.assertEqual(ask(*args), ask(*args))
        with self.assertRaisesRegex(ValueError, "changed"):
            ask(model, "model", path, "changed", {}, ("source",))
        model.complete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
