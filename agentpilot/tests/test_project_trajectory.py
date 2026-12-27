"""Public evidence and bounded sampling for stochastic project hosts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agentpilot.project.alternatives import Alternative
from agentpilot.project.models import InvalidResponse
from agentpilot.project.proposals import public_patterns
from agentpilot.project.trajectory import investigate
from test_project_adapter import receipt


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.client = Mock()
        self.sample = Mock(return_value={"passed": True})
        self.inputs = dict(
            goal="Improve the policy",
            contract="Return a string",
            source="incumbent",
            development={"a": {"passed": False}, "b": {"passed": True}},
            reserve={"c": {"dimension": "new"}},
            candidates={"edit": Alternative("alternative", "hidden-id", True, ("a",))},
            experiments=[],
            history=[],
            sample=self.sample,
        )

    def run_review(self, case="", compare="", action="continue_program_rsi", nominate=""):
        self.client.complete.side_effect = [
            receipt({"case": case, "compare": compare, "hypothesis": "One explanation"}),
            receipt({"diagnosis": "observations", "action": action, "trust": "use",
                     "focus": "A question", "nominate": nominate}),
        ]
        return investigate(self.client, "model", self.folder, **self.inputs)

    def test_repeated_edits_do_not_multiply_coverage_or_cross_revisions(self):
        history = [
            {"attempts": [{"development_passes": ["b"]}]},
            {"status": "accepted"},
            {"attempts": [{"development_passes": ["a", "b"]}]},
            {"status": "rejected"},
            {"attempts": [{"development_passes": ["b", "a"]}, {"development_passes": []}]},
        ]
        self.assertEqual(public_patterns(self.inputs["development"], history), [
            {"passed": ["a", "b"], "edits": 2}, {"passed": [], "edits": 1},
        ])

    def test_repeat_preserves_original_observation_and_only_contrasts_public_runs(self):
        self.inputs["history"] = [{"batch": 1, "private": "secret"}]
        self.sample.side_effect = [{"passed": True}, {"passed": False}]
        observed, reply = self.run_review("a", "edit")
        self.assertEqual([c.args for c in self.sample.call_args_list], [
            ("a", "incumbent"), ("a", "alternative"),
        ])
        self.assertTrue(observed["current"]["passed"])
        self.assertFalse(observed["alternative"]["passed"])
        self.assertEqual(reply["nominate"], "")
        for call in self.client.complete.call_args_list:
            request = call.args[0]
            self.assertNotIn("secret", request.prompt)
            self.assertNotIn("hidden-id", request.prompt)
            self.assertNotIn("retestable", request.prompt)
            self.assertFalse(json.loads(request.prompt)["development"]["a"]["passed"])
        actions = request.response_schema["properties"]["action"]["enum"]
        self.assertNotIn("add_tasks", actions)
        self.assertIn("finish", actions)

    def test_passing_probe_can_protect_against_regressions(self):
        observed, reply = self.run_review("c", "edit", "add_tasks", "edit")
        self.assertEqual(reply["action"], "add_tasks")
        self.assertEqual(observed["compared"], reply["nominate"])
        self.assertEqual(self.sample.call_count, 2)
        self.assertEqual(set(self.inputs["development"]), {"a", "b"})

    def test_missing_result_cannot_offer_extension(self):
        self.sample.return_value = {"passed": None}
        with self.assertRaises(InvalidResponse):
            self.run_review("c", action="add_tasks")

    def test_unknown_id_never_reaches_host(self):
        with self.assertRaises(InvalidResponse):
            self.run_review("private")
        self.sample.assert_not_called()

    def test_declining_is_free_and_an_untested_edit_cannot_be_nominated(self):
        with self.assertRaises(InvalidResponse):
            self.run_review(compare="edit", nominate="edit")
        self.sample.assert_not_called()

    def test_no_probe_or_comparison_required(self):
        self.inputs.update(candidates={}, reserve={})
        observed, reply = self.run_review()
        self.sample.assert_not_called()
        self.assertEqual(reply["action"], "continue_program_rsi")
        self.assertNotIn("current", observed)

    def test_overlap_is_rejected_before_any_call(self):
        self.inputs["reserve"]["a"] = {}
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_review("a")
        self.client.complete.assert_not_called()
        self.sample.assert_not_called()
