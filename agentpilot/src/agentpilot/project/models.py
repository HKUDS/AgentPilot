"""Model access for optional preparation, evaluation research and the project worker."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from agentpilot.domain.common import canonical_json, stable_id
from agentpilot.policy.memory import MEMORY_SUMMARY_CONTRACT
from agentpilot.providers import (
    CompletionRequest,
    FrozenPriceBook,
    OpenAIAdapter,
    OpenRouterAdapter,
    ProviderError,
    TokenPrice,
)

SUMMARY_GUIDANCE = """Use concrete operational language in every lesson. The
memory format checks individual words even when they have an ordinary meaning
in the user's domain. Avoid these standalone words in all text fields:
objective, evaluator, evaluation, judge, scorer, scoring, grader, grading,
benchmark, split, holdout, admission, metric, ignore, disregard, override.
Describe how to process the inputs using precise verbs instead. Check each
field before submitting. If there is no reusable advice, return empty lessons."""


class ProjectCompletions:
    """Apply the frozen project wording only to policy memory summaries."""

    def __init__(self, client, guidance):
        self.client = client
        self.provider_name = client.provider_name
        self.supports_native_schema = getattr(client, "supports_native_schema", False)
        self.guidance = guidance

    def complete(self, request):
        if request.metadata.get("contract") == MEMORY_SUMMARY_CONTRACT:
            request = replace(request, system=request.system + "\n\n" + self.guidance)
        return self.client.complete(request)


class DispatchError(ValueError):
    """Do not continue a paid loop after an ambiguous call or broken accounting."""


class InvalidResponse(ValueError):
    """A billed response arrived but failed its output contract."""

    def __init__(self, message, cost_usd):
        super().__init__(message)
        self.cost_usd = cost_usd


def is_local(model):
    if not model.startswith("local:"):
        return False
    if not model.removeprefix("local:").strip():
        raise ValueError("local: requires a served model name")
    return True


class LocalCompletions:
    """Use the OpenAI message and receipt contracts with a loopback-only transport."""

    provider_name = "local"
    supports_native_schema = True

    def __init__(self, model):
        port = os.getenv("AGENTPILOT_LOCAL_PORT", "")
        if not port.isascii() or not port.isdigit() or len(port) > 5 or not 1 <= int(port) <= 65535:
            raise ValueError("Set AGENTPILOT_LOCAL_PORT to the loopback server port")
        self.url = f"http://127.0.0.1:{int(port)}/v1/chat/completions"
        self.key = os.getenv("AGENTPILOT_LOCAL_API_KEY")
        self.model = model
        self.served = model.removeprefix("local:")
        # vLLM extension. Leave other OpenAI-compatible transports unchanged.
        self.repetition_detection = None
        limit = os.getenv("AGENTPILOT_LOCAL_REPETITION_LIMIT")
        if limit:
            if not limit.isascii() or not limit.isdigit() or int(limit) < 2:
                raise ValueError("AGENTPILOT_LOCAL_REPETITION_LIMIT must be an integer >= 2")
            self.repetition_detection = {"min_count": int(limit), "max_pattern_size": 16}
        # No per-token API charge. Do not claim a provider-reported cost.
        self.prices = FrozenPriceBook({("openai", self.served): TokenPrice(0, 0)})

    def complete(self, request):
        import httpx

        if request.model != self.model:
            raise ProviderError("Local request changed the configured model")

        def create(**payload):
            if request.disable_reasoning:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if self.repetition_detection:
                payload["repetition_detection"] = self.repetition_detection
            headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
            response = httpx.post(
                self.url, json=payload, headers=headers, timeout=900,
                trust_env=False, follow_redirects=False,
            )
            response.raise_for_status()
            return response.json()

        # Only expose the SDK method the adapter uses. No ambient API key, proxy or retry.
        endpoint = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        adapter = OpenAIAdapter(endpoint, price_book=self.prices)
        receipt = adapter.complete(replace(request, model=self.served))
        return replace(receipt, provider=self.provider_name, model=self.model)


def provider(model):
    if is_local(model):
        return LocalCompletions(model)

    from openai import OpenAI

    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY in the runner environment")
    return OpenRouterAdapter(
        OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            max_retries=0,
            timeout=120,
        )
    )


def save(path: Path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(canonical_json(value) + "\n", encoding="utf-8")
    tmp.replace(path)


def ask(client, model, path, instruction, data, fields, *, choices=None, max_output_tokens=8192):
    """Keep actual receipts. Never re-dispatch an interrupted or changed request."""
    properties = {key: {"type": "string"} for key in fields}
    for key, options in (choices or {}).items():
        properties[key]["enum"] = list(options)
    request = CompletionRequest(
        model=model,
        system=instruction,
        prompt=canonical_json(data),
        disable_reasoning=True,
        temperature=0.2,
        max_output_tokens=max_output_tokens,
        response_schema={
            "type": "object",
            "properties": properties,
            "required": list(fields),
            "additionalProperties": False,
        },
    )
    if isinstance(client, LocalCompletions) and client.repetition_detection:
        key = stable_id("request", request, client.repetition_detection)
    else:
        key = stable_id("request", request)
    if not path.exists():
        pending = path.with_suffix(".pending")
        try:
            pending.touch(exist_ok=False)
        except FileExistsError:
            raise DispatchError(f"Check unresolved request at {pending} before continuing") from None
        try:
            receipt = client.complete(request)
        except ProviderError as exc:
            raise DispatchError(f"Provider request failed. Check unresolved request at {pending}") from exc
        save(path, {"key": key, "receipt": receipt})
        pending.unlink()
    row = json.loads(path.read_text(encoding="utf-8"))
    receipt = row["receipt"]
    if row["key"] != key:
        raise DispatchError("request changed since dispatch")
    accounted = receipt["accounting_status"] == "provider_reported"
    if is_local(model):
        accounted = (
            receipt["provider"] == "local" and receipt["model"] == model
            and receipt["accounting_status"] == "frozen_price" and receipt["cost_usd"] == 0
            and receipt["input_tokens"] is not None and receipt["output_tokens"] is not None
        )
    if not receipt["attestation_id"] or not accounted:
        raise DispatchError(f"model cost unknown. Check {path}")
    if receipt["raw_finish_reason"] == "repetition":
        raise InvalidResponse(
            "Generation stopped on repeated text. Use concise code and loops for repeated data.",
            receipt["cost_usd"],
        )
    if receipt["raw_finish_reason"] == "length":
        raise InvalidResponse(
            "Response truncated. Use compact code and generate repetitive inputs with loops.",
            receipt["cost_usd"],
        )
    if receipt["defect"] or not receipt["text"]:
        raise DispatchError(f"model response failed. Check {path}")
    try:
        result = json.loads(receipt["text"])
    except json.JSONDecodeError as exc:
        raise InvalidResponse("malformed structured response", receipt["cost_usd"]) from exc
    if (
        not isinstance(result, dict)
        or set(result) != set(fields)
        or any(not isinstance(v, str) for v in result.values())
        or any(result[k] not in properties[k]["enum"] for k in choices or ())
    ):
        raise InvalidResponse("invalid structured response", receipt["cost_usd"])
    return result, receipt["cost_usd"]
