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
from agentpilot.project.models import ask
from agentpilot.project.prepare import prepare
from agentpilot.project.repository import ENTRY
from agentpilot.project.sandbox import _BOOTSTRAP
from agentpilot.providers import AccountingStatus, ProviderReceipt

PROGRAM = "def solve(data):\n    return len(data)\n"
GOAL = "Count unique words in a list"
CONTRACT = "Input string array, output integer."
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
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt({"case": "none", "issue": "", "expected": ""}),
            receipt({"case_0": '["b", "a", "b"]', "case_1": "[]"}),
            receipt({"case_1": '["private"]'}),
            receipt({"source": PROGRAM}),
        ]
        report = prepare(**args, generate_missing=True)
        self.assertEqual(report["development_passed"], 1)
        prompts = [json.loads(call.args[0].prompt) for call in model.complete.call_args_list]
        self.assertEqual(prompts[1], {"goal": GOAL, "contract": CONTRACT, "inputs": [["one", "one"], []]})
        self.assertNotIn("private", str(prompts[2]))
        self.assertEqual(prompts[4]["development"], {"case_1": ["empty", []]})
        self.assertEqual(prompts[5], {"goal": GOAL, "contract": CONTRACT})
        _, _, suite = load_snapshot(load_app_config(report["config"]))
        self.assertIn("private", suite.tasks[1].validation)
        self.assertNotIn("private", str(suite.development))

    def test_two_implementations_can_detect_a_bad_model_control(self):
        client = Mock()
        client.complete.return_value = receipt({"source": "def reference(x): return len(set(x))"})
        original, controls = author.resolve_controls(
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
        self.assertEqual(controls, [[["a", "a"], 1, 2], [[], 0, 1]])
        self.assertEqual(
            json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL, "contract": CONTRACT}
        )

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

    def test_review_repairs_an_observed_contradiction_before_freezing_the_suite(self):
        client = Mock()
        client.complete.side_effect = [
            receipt({"case": "case_0", "issue": "Duplicate words must count once", "expected": "1"}),
            receipt({"source": "def reference(data): return len(set(data))"}),
            receipt({"case": "none", "issue": "", "expected": ""}),
        ]
        repaired = author.review_reference(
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
        self.assertEqual(checks.answers("image", repaired, "reference", [["new", "new"]]), [{"answer": 1}])
        first, repair, second = [json.loads(c.args[0].prompt) for c in client.complete.call_args_list]
        self.assertEqual(first["observations"]["case_0"]["output"], 2)
        self.assertEqual(second["observations"]["case_0"]["output"], 1)
        self.assertEqual(first["observations"]["case_0"]["input"], second["observations"]["case_0"]["input"])
        self.assertEqual(repair, {"goal": GOAL, "contract": CONTRACT})

    def test_review_cannot_override_a_matching_independent_implementation(self):
        client = Mock()
        base = "def reference(data): return len(set(data))"
        client.complete.side_effect = [
            receipt({"case": "case_0", "issue": "Count all words", "expected": "2"}),
            receipt({"source": "def reference(data): return len(dict.fromkeys(data))"}),
        ]
        checked = author.review_reference(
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
        self.assertEqual(
            json.loads(client.complete.call_args.args[0].prompt), {"goal": GOAL, "contract": CONTRACT}
        )

    def test_only_missing_program_is_generated(self):
        args = self.inputs()
        args["program"] = None
        self.client.return_value.complete.return_value = receipt({"source": PROGRAM})
        prepare(**args, generate_missing=True)
        self.client.return_value.complete.assert_called_once()
        prompt = self.client.return_value.complete.call_args.args[0].prompt
        self.assertEqual(json.loads(prompt), {"goal": GOAL, "contract": CONTRACT})

    def test_program_is_preserved_when_adapter_missing(self):
        args = self.inputs()
        args["adapter"] = None
        self.client.return_value.complete.side_effect = [
            receipt({}, raw_finish_reason="length"),
            receipt({"source": BASE, "contract": CONTRACT, "blocked": "none"}),
            receipt({"correct_0": "1", "wrong_0": "2", "correct_1": "0", "wrong_1": "1"}),
            receipt({"case": "none", "issue": "", "expected": ""}),
            receipt({"case_0": '["a","a","a"]', "case_1": '["b"]'}),
        ]
        report = prepare(**args, generate_missing=True)
        self.assertEqual(report["development_passed"], 1)
        self.assertEqual((args["output"] / "program" / ENTRY).read_text(), PROGRAM)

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
