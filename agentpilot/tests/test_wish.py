"""A user can leave a wish alone, or steer it without resetting the working preview."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from agentpilot.app.cli import main
from agentpilot.project import checks
from agentpilot.project.author import ClarificationNeeded
from agentpilot.project.prepare import digest
from agentpilot.project.wish import Wish
from agentpilot.webui.studio import serve
from test_project_adapter import GOAL, PROGRAM, receipt, run_fixture

PLAN = dict(
    title="Words", decision="build", summary="Count distinct words", question="",
    interface="Array of strings to a count", sample='["A", "A"]',
)
BOUNDARY = dict(input_type="array", input_quote="a list", output_type="any", output_quote="")
CORRECT = "def solve(data): return len(set(data))\n"


class WishTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.wish = Wish(Path(root) / "example")
        self.enterContext(patch.object(checks, "invoke", run_fixture))
        self.enterContext(patch("agentpilot.project.wish.resolve_image", return_value="image"))
        self.client = self.enterContext(patch("agentpilot.project.wish.provider")).return_value
        self.prepare = self.enterContext(patch("agentpilot.project.wish.prepare"))
        self.evolve = self.enterContext(patch("agentpilot.project.wish.evolve"))
        self.prepare.return_value = {"config": "runtime.toml"}

    def outcome(self, selected=PROGRAM, verdict="unchanged"):
        def evolve(*, config, output, batches, on_progress):
            on_progress(1)
            self.assertEqual(self.wish.state()["phase"], "improving")
            path = output.parent / "best.py"
            path.write_text(selected)
            return {
                "program": str(path), "selected": digest(selected), "batches": [{}],
                "confirmation": {"outcome": verdict}, "status": "budget_exhausted",
                "pairs": 2, "scores": {digest(selected): {"development": 2}},
            }
        self.evolve.side_effect = evolve

    def test_clarify_once_preview_before_rsi_and_question_is_read_only(self):
        self.client.complete.side_effect = [
            receipt(dict(PLAN, decision="clarify", question="Treat case as distinct?")),
            receipt(PLAN), receipt(BOUNDARY), receipt({"source": PROGRAM}),
            receipt({"answer": "Your version counts all entries."}),
        ]
        self.wish.create(GOAL, "model")
        self.assertEqual(self.wish.run(1)["phase"], "waiting")
        self.prepare.assert_not_called()
        self.wish.change(1, answer="Yes")
        with self.assertRaises(ValueError):
            self.wish.change(1, answer="No")

        def prepare(**kwargs):
            self.assertIn("Yes", kwargs["goal"])
            self.assertNotIn(PLAN["summary"], kwargs["goal"])
            self.assertEqual(self.wish.state()["phase"], "checking")
            self.assertEqual(self.wish.try_input(0, ["x", "x"]), {"answer": 2})
            return {"config": "runtime.toml"}

        self.prepare.side_effect = prepare
        self.outcome(CORRECT, "confirmed")
        state = self.wish.run(2)
        self.assertEqual(state["phase"], "done")
        self.assertTrue(state["result"]["changed"])
        self.assertEqual([v["output"] for v in state["versions"]], [2, 1])
        self.assertEqual(self.wish.explain("Why two?", 0), "Your version counts all entries.")
        self.assertEqual(self.wish.state(), state)
        self.assertEqual(self.wish.source(1), CORRECT)
        self.assertEqual(json.loads(self.client.complete.call_args.args[0].prompt)["visible_source"], PROGRAM)
        with self.assertRaises(FileExistsError):
            self.wish.run(2)

    def test_delegation_persists_only_the_explicit_choice(self):
        self.client.complete.side_effect = [
            receipt(dict(PLAN, decision="clarify", question="Which case rule?")),
            receipt(dict(PLAN, choice="Treat A and a as distinct.")), receipt(BOUNDARY),
        ]
        self.wish.create(GOAL, "model", program=CORRECT)
        self.wish.run(1)
        with self.assertRaises(ValueError):
            self.wish.change(1, answer="Yes", delegate=True)
        self.outcome(CORRECT)
        self.wish.change(1, delegate=True)
        state = self.wish.run(2)
        self.assertEqual(state["history"][0]["choice"], "Treat A and a as distinct.")
        self.assertIn("Treat A and a as distinct.", self.prepare.call_args.kwargs["goal"])
        self.assertNotIn(PLAN["summary"], self.prepare.call_args.kwargs["goal"])
        self.assertEqual(self.wish.change(2, instruction="Trim spaces")["history"][0], state["history"][0])

    def test_supplied_program_and_user_example_are_preserved(self):
        pairs = [[["two", "words"], 2]]
        self.client.complete.side_effect = [receipt(PLAN)]
        self.wish.create(GOAL, "model", program=PROGRAM, examples=pairs)
        self.outcome()
        state = self.wish.run(1)
        self.assertFalse(state["result"]["changed"])
        self.assertEqual(self.wish.source(0), PROGRAM)
        self.assertEqual(self.prepare.call_args.kwargs["examples"], pairs)
        self.assertEqual(state["versions"][0]["sample"], pairs[0][0])
        self.assertEqual(len(state["versions"]), 1)
        with self.assertRaises(ValueError):
            self.wish.source(-1)
        (self.wish.root / "r000001" / "draft.py").write_text(CORRECT)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.wish.source(0)

    def test_corrected_example_is_checked_on_draft_and_replacement(self):
        self.client.complete.side_effect = [
            receipt(PLAN), receipt({"source": PROGRAM}), receipt({"source": CORRECT}),
        ]
        self.wish.create(GOAL, "model", examples=[[["x", "x"], 2]])
        self.wish.change(1, example=[["x", "x"], 1])
        self.outcome(PROGRAM, "confirmed")
        with self.assertRaises(checks.ControlMismatch):
            self.wish.run(2)
        state = self.wish.state()
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["examples"], [[["x", "x"], 1]])
        self.assertEqual(len(state["versions"]), 1)
        self.assertEqual(self.wish.source(0), CORRECT)
        self.assertEqual(self.prepare.call_args.kwargs["examples"], state["examples"])

    def test_superseded_work_cannot_publish_into_a_new_revision(self):
        self.wish.create(GOAL, "model", program=PROGRAM)
        self.client.complete.side_effect = [receipt(PLAN), receipt(BOUNDARY)]

        def revise(**kwargs):
            self.wish.change(1, instruction="Case insensitive")
            return {"config": "runtime.toml"}

        self.prepare.side_effect = revise
        state = self.wish.run(1)
        self.evolve.assert_not_called()
        self.assertEqual((state["revision"], state["phase"]), (2, "planning"))
        self.assertEqual(self.wish.source(0), PROGRAM)
        self.assertEqual(self.wish.run(1), state)

    def test_late_question_and_unsupported_goal_do_not_start_evolution(self):
        self.client.complete.side_effect = [
            receipt(PLAN), receipt(BOUNDARY), receipt(dict(PLAN, decision="unsupported")),
        ]
        self.wish.create(GOAL, "model", program=PROGRAM)
        self.prepare.side_effect = ClarificationNeeded("Which encoding?")
        self.assertEqual(self.wish.run(1)["question"], "Which encoding?")
        self.wish.change(1, instruction="Build a hosted service instead")
        self.assertEqual(self.wish.run(2)["phase"], "unsupported")
        self.evolve.assert_not_called()

    def test_cli_status_has_no_provider_side_effects(self):
        self.wish.create(GOAL, "model")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["wish", "--output", str(self.wish.root), "--status"]), 0)
        self.assertEqual(json.loads(output.getvalue()), self.wish.state())
        self.client.complete.assert_not_called()

    def test_private_studio_accepts_only_its_own_link_and_model(self):
        root = self.wish.root.parent
        self.wish.create(GOAL, "different")
        self.client.complete.return_value = receipt(dict(PLAN, decision="clarify", question="Case?"))
        with serve(root, "model") as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            token = server.url.split("#")[1]

            def post(path, data, **extra):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
                headers = {"Content-Type": "application/json", "X-Studio": token, **extra}
                try:
                    conn.request("POST", "/api/" + path, json.dumps(data), headers)
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    conn.close()

            try:
                self.assertEqual(post("list", {}, **{"X-Studio": "invalid"})[0], 403)
                self.assertEqual(post("list", {}, Origin="https://other.invalid")[0], 403)
                self.assertEqual(post("list", {}, Host="other.invalid")[0], 403)
                self.assertEqual(post("list", {})[1]["items"], [])
                self.assertEqual(post("state", {"id": "example"})[0], 400)
                self.assertEqual(post("state", {"id": ".."})[0], 400)
                status, created = post("new", {"goal": GOAL})
                self.assertEqual(status, 200)
                self.assertEqual(post("state", created)[1]["goal"], GOAL)
                self.assertEqual(post("list", {})[1]["items"][0]["id"], created["id"])
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(Wish(root / created["id"]).state()["phase"], "waiting")
