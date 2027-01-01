"""Loopback project inference without a GPU, network, credentials or optional SDK."""

import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agentpilot.app.model_harnesses import (
    DurablePromptCompletion,
    ProviderProposerHarness,
)
from agentpilot.project.models import DispatchError, InvalidResponse, ProjectCompletions, ask, provider
from agentpilot.project.prepare import runtime
from agentpilot.providers import CompletionRequest, ProviderError

MODEL = "local:example/test"


class LocalProjectTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "worker.json"
        self.http = Mock()
        self.reply = {
            "model": "example/test",
            "id": "local-1",
            "usage": {"prompt_tokens": 31, "completion_tokens": 10},
            "choices": [
                {"message": {"content": '{"value":"ok"}'}, "finish_reason": "stop"}
            ],
        }
        self.http.post.return_value.json.return_value = self.reply
        self.enterContext(patch.dict(sys.modules, {"httpx": self.http}))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AGENTPILOT_LOCAL_PORT": "8001",
                    "AGENTPILOT_LOCAL_API_KEY": "private",
                    "OPENAI_API_KEY": "unrelated",
                    "OPENROUTER_API_KEY": "remote",
                    "HTTP_PROXY": "http://unrelated.invalid",
                },
                clear=True,
            )
        )

    def query(self, model=MODEL):
        return ask(provider(model), model, self.path, "system", {"data": 1}, ("value",))

    def test_local_request_and_replay(self):
        del os.environ["OPENROUTER_API_KEY"]
        self.assertEqual(self.query(), ({"value": "ok"}, 0))
        self.assertEqual(self.query(), ({"value": "ok"}, 0))
        self.http.post.assert_called_once()
        args, kwargs = self.http.post.call_args
        self.assertEqual(args, ("http://127.0.0.1:8001/v1/chat/completions",))
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer private"})
        self.assertFalse(kwargs["trust_env"])
        self.assertFalse(kwargs["follow_redirects"])
        body = kwargs["json"]
        self.assertEqual(body["model"], "example/test")
        self.assertNotIn("repetition_detection", body)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertNotIn("private", self.path.read_text())
        row = json.loads(self.path.read_text())["receipt"]
        self.assertEqual((row["model"], row["provider"]), (MODEL, "local"))
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (31, 10))
        self.assertEqual(row["accounting_status"], "frozen_price")

    def test_local_repetition_stop_is_incomplete_even_with_parseable_json(self):
        os.environ["AGENTPILOT_LOCAL_REPETITION_LIMIT"] = "12"
        self.reply["choices"][0]["finish_reason"] = "repetition"
        for _ in range(2):
            with self.assertRaisesRegex(InvalidResponse, "repeated text"):
                self.query()
        self.assertEqual(
            self.http.post.call_args.kwargs["json"]["repetition_detection"],
            {"min_count": 12, "max_pattern_size": 16},
        )
        os.environ["AGENTPILOT_LOCAL_REPETITION_LIMIT"] = "15"
        with self.assertRaisesRegex(DispatchError, "request changed"):
            self.query()
        os.environ["AGENTPILOT_LOCAL_REPETITION_LIMIT"] = "1"
        with self.assertRaisesRegex(ValueError, "REPETITION_LIMIT"):
            self.query()
        self.http.post.assert_called_once()

    def test_bad_route_never_falls_back_to_cloud(self):
        for port in (
            "",
            "0",
            "-1",
            "65536",
            "localhost:8000",
            "8000@elsewhere",
            "８０００",
        ):
            with (
                self.subTest(port=port),
                patch.dict(os.environ, AGENTPILOT_LOCAL_PORT=port),
                self.assertRaisesRegex(ValueError, "AGENTPILOT_LOCAL_PORT"),
            ):
                provider(MODEL)
        with self.assertRaisesRegex(ValueError, "served model name"):
            provider("local: ")
        with self.assertRaises(ProviderError):
            provider(MODEL).complete(
                CompletionRequest(model="other", prompt="hi", disable_reasoning=False)
            )
        self.http.post.assert_not_called()

    def test_missing_or_inconsistent_receipts_do_not_pass(self):
        for changed in (
            {"id": None},
            {"model": "unexpected"},
            {"usage": {}},
            {"usage": {**self.reply["usage"], "cost": 1}},
        ):
            self.http.post.return_value.json.return_value = {**self.reply, **changed}
            with self.subTest(changed=changed), self.assertRaises(DispatchError):
                self.query()
            self.path.unlink()
        del os.environ["AGENTPILOT_LOCAL_API_KEY"]
        self.http.post.side_effect = TimeoutError("server unavailable")
        with self.assertRaises(DispatchError):
            self.query()
        self.assertEqual(self.http.post.call_args.kwargs["headers"], {})

    def test_unprefixed_model_still_uses_paid_provider(self):
        sdk = Mock()
        with patch.dict(sys.modules, {"openai": sdk}):
            self.assertEqual(provider("vendor/model").provider_name, "openrouter")
            self.assertEqual(sdk.OpenAI.call_args.kwargs["api_key"], "remote")
            del os.environ["OPENROUTER_API_KEY"]
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                provider("vendor/model")
        self.http.post.assert_not_called()

    def test_runtime_scopes_zero_api_price_to_local(self):
        for model, name in ((MODEL, "local"), ("vendor/model", "openrouter")):
            config = tomllib.loads(runtime(model, "example"))
            self.assertIs(
                config["runtime"]["require_provider_reported_cost"],
                name == "openrouter",
            )
            policy = config["policy"]
            for profile in [
                policy["proposer"],
                *[policy["memory"][k] for k in ("ranker", "summarizer")],
            ]:
                self.assertEqual((profile["provider"], profile["model"]), (name, model))
            self.assertEqual(config["environment"]["settings"]["model"], model)

    def test_schema_support_is_explicit_for_policy_calls(self):
        schema = {"type": "object"}
        for client, native in (
            (ProjectCompletions(provider(MODEL), "guidance"), True),
            (SimpleNamespace(provider_name="openrouter"), True),
            (SimpleNamespace(provider_name="openai"), False),
            (Mock(provider_name="custom"), False),
            (None, False),
        ):
            with self.subTest(client=client):
                completion = Mock(provider=client)
                harness = ProviderProposerHarness(completion, model=MODEL)
                self.assertIs(harness._supports_native_schema(), native)
                prompt = DurablePromptCompletion(
                    completion, "run", "batch", "rank", MODEL, "system"
                )
                prompt.complete("rank", call_id="call", response_schema=schema)
                request = completion.complete.call_args.args[0]
                self.assertEqual(request.response_schema, schema if native else None)
