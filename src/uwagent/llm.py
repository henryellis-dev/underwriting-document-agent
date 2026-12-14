"""Structured-output providers behind one interface.

``structured(system, user, schema)`` returns a validated instance of ``schema`` plus token usage. The
Anthropic and Bedrock providers force a single tool call whose input schema is the Pydantic schema, so the
model cannot answer in prose; OpenAI uses JSON-schema response format. ``RuleProvider`` is a deterministic
label parser for the synthetic corpus: tests, CI and local demos run with no network and no key.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class Provider(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client: object | None = None, max_tokens: int = 8000):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("UW_MODEL", "claude-opus-5-5")
        self.max_tokens = max_tokens

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        tool = {"name": "submit_extraction", "description": "Submit the extracted fields with their line citations.",
                "input_schema": schema.model_json_schema()}
        msg = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
            tools=[tool], tool_choice={"type": "tool", "name": tool["name"]},
        )
        block = next(b for b in msg.content if b.type == "tool_use")
        return schema.model_validate(block.input), Usage(msg.usage.input_tokens, msg.usage.output_tokens)


class BedrockProvider(AnthropicProvider):
    """Claude on AWS Bedrock: same request shape, AWS credentials and a Bedrock model id."""

    name = "bedrock"

    def __init__(self, model: str | None = None, region: str | None = None, max_tokens: int = 8000):
        import anthropic

        super().__init__(model=model or os.environ["UW_BEDROCK_MODEL"],
                         client=anthropic.AnthropicBedrock(aws_region=region or os.environ.get("AWS_REGION", "us-east-1")),
                         max_tokens=max_tokens)


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None, client: object | None = None):
        if client is None:
            import openai

            client = openai.OpenAI()
        self.client = client
        self.model = model or os.environ.get("UW_OPENAI_MODEL", "gpt-4.1")

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}},
        )
        u = resp.usage
        return schema.model_validate(json.loads(resp.choices[0].message.content)), Usage(u.prompt_tokens, u.completion_tokens)


# -- offline -----------------------------------------------------------------------------------------
_LABELS: dict[str, tuple[str, ...]] = {
    "employer_name": ("employer",), "employee_name": ("employee",), "pay_period_start": ("pay period",),
    "pay_period_end": ("pay period",), "pay_date": ("pay date",), "pay_frequency": ("pay frequency",),
    "gross_pay": ("gross pay",), "net_pay": ("net pay",), "ytd_gross": ("ytd gross",), "overtime_pay": ("overtime",),
    "bank_name": ("bank",), "account_holder": ("account holder",), "period_start": ("statement period",),
    "period_end": ("statement period",), "opening_balance": ("opening balance",), "closing_balance": ("closing balance",),
    "tax_year": ("tax year",), "wages": ("wages, tips, other compensation", "wages"),
}
_LINE = re.compile(r"^\[(p\d+:l\d+)\] (.*)$")
_TXN = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(.+?)\s+([\d,]+\.\d{2})\s+(CR|DR)$")


class RuleProvider:
    """Parses ``Label: value`` lines of the synthetic documents. Same contract, zero tokens."""

    name = "rules"

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        wanted = re.findall(r"^- (\w+) \(", user, re.M)
        lines = [m.groups() for m in map(_LINE.match, user.splitlines()) if m]
        fields: dict[str, dict] = {}
        for name in wanted:
            for lid, text in lines:
                label, _, value = text.partition(":")
                if value and label.strip().lower() in _LABELS.get(name, ()):
                    v = value.strip()
                    if " to " in v and name.endswith(("_start", "_end")):
                        v = v.split(" to ")[0 if name.endswith("_start") else 1].strip()
                    fields[name] = {"value": v, "line_id": lid}
                    break
            else:
                fields[name] = {"value": None, "line_id": None}
        txns = [{"posted": m[0], "description": m[1], "amount": m[2], "direction": "credit" if m[3] == "CR" else "debit", "line_id": lid}
                for lid, text in lines if (m := _TXN.match(text.strip())) and (m := m.groups())]
        return schema.model_validate({"fields": fields, "transactions": txns}), Usage()


def from_env() -> Provider:
    kind = os.environ.get("UW_PROVIDER", "rules")
    return {"anthropic": AnthropicProvider, "bedrock": BedrockProvider, "openai": OpenAIProvider, "rules": RuleProvider}[kind]()
