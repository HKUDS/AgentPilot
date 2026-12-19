"""Explicit OpenRouter access for optional preparation and the single-file worker."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agentpilot.domain.common import canonical_json, stable_id
from agentpilot.providers import CompletionRequest, OpenRouterAdapter, ProviderError


class InvalidResponse(ValueError):
    """A billed response arrived but failed its output contract."""

    def __init__(self, message, cost_usd):
        super().__init__(message)
        self.cost_usd = cost_usd


def provider():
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


def ask(client, model, path, instruction, data, fields):
    """Keep actual receipts. Never re-dispatch an interrupted or changed request."""
    request = CompletionRequest(
        model=model,
        system=instruction,
        prompt=canonical_json(data),
        disable_reasoning=True,
        temperature=0.2,
        max_output_tokens=8192,
        response_schema={
            "type": "object",
            "properties": {key: {"type": "string"} for key in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
    )
    key = stable_id("request", request)
    if not path.exists():
        pending = path.with_suffix(".pending")
        try:
            pending.touch(exist_ok=False)
        except FileExistsError:
            raise ValueError(f"Check unresolved request at {pending} before continuing") from None
        try:
            receipt = client.complete(request)
        except ProviderError as exc:
            raise ValueError(f"Provider request failed. Check unresolved request at {pending}") from exc
        save(path, {"key": key, "receipt": receipt})
        pending.unlink()
    row = json.loads(path.read_text(encoding="utf-8"))
    receipt = row["receipt"]
    if row["key"] != key:
        raise ValueError("request changed since dispatch")
    if not receipt["attestation_id"] or receipt["accounting_status"] != "provider_reported":
        raise ValueError(f"model cost unknown. Check {path}")
    if receipt["raw_finish_reason"] == "length":
        raise InvalidResponse(
            "Response truncated. Use compact code and generate repetitive inputs with loops.",
            receipt["cost_usd"],
        )
    if receipt["defect"] or not receipt["text"]:
        raise ValueError(f"model response failed. Check {path}")
    try:
        result = json.loads(receipt["text"])
    except json.JSONDecodeError as exc:
        raise InvalidResponse("malformed structured response", receipt["cost_usd"]) from exc
    if (
        not isinstance(result, dict)
        or set(result) != set(fields)
        or any(not isinstance(v, str) for v in result.values())
    ):
        raise InvalidResponse("invalid structured response", receipt["cost_usd"])
    return result, receipt["cost_usd"]
