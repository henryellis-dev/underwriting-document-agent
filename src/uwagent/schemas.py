"""What is extracted from each document type, and the typed result with citations."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

FieldKind = Literal["money", "date", "text", "enum"]

# field name -> (kind, required, allowed values for enums)
SCHEMAS: dict[str, dict[str, tuple[FieldKind, bool, tuple[str, ...]]]] = {
    "paystub": {
        "employer_name": ("text", True, ()),
        "employee_name": ("text", True, ()),
        "pay_period_start": ("date", True, ()),
        "pay_period_end": ("date", True, ()),
        "pay_date": ("date", True, ()),
        "pay_frequency": ("enum", True, ("weekly", "biweekly", "semi-monthly", "monthly")),
        "gross_pay": ("money", True, ()),
        "net_pay": ("money", True, ()),
        "ytd_gross": ("money", True, ()),
        "overtime_pay": ("money", False, ()),
    },
    "bank_statement": {
        "bank_name": ("text", True, ()),
        "account_holder": ("text", True, ()),
        "period_start": ("date", True, ()),
        "period_end": ("date", True, ()),
        "opening_balance": ("money", True, ()),
        "closing_balance": ("money", True, ()),
    },
    "w2": {
        "employer_name": ("text", True, ()),
        "employee_name": ("text", True, ()),
        "tax_year": ("text", True, ()),
        "wages": ("money", True, ()),
    },
}


class CitedValue(BaseModel):
    """What the model returns for one field: a raw value and the line it read it from."""

    value: str | None = Field(description="the value exactly as printed, or null if absent")
    line_id: str | None = Field(default=None, description="id of the line the value appears on, e.g. p1:l7")


class Transaction(BaseModel):
    posted: str
    description: str
    amount: str
    direction: Literal["credit", "debit"]
    line_id: str


class ExtractionResponse(BaseModel):
    """The structured output contract every provider must satisfy."""

    fields: dict[str, CitedValue]
    transactions: list[Transaction] = Field(default_factory=list)


class Field_(BaseModel):
    name: str
    value: Decimal | date | str | None
    raw: str | None
    line_id: str | None
    verified: bool
    confidence: float
    issue: str | None = None


class Extraction(BaseModel):
    doc_id: str
    doc_type: str
    fields: dict[str, Field_]
    transactions: list[dict] = Field(default_factory=list)
    provider: str
    prompt_version: str

    def get(self, name: str):
        """A verified value in its declared type (state is checkpointed as JSON, so values are re-typed here)."""
        f = self.fields.get(name)
        if not f or not f.verified or f.value is None:
            return None
        kind = SCHEMAS[self.doc_type][name][0]
        if kind == "money":
            return Decimal(str(f.value))
        if kind == "date":
            return f.value if isinstance(f.value, date) else date.fromisoformat(str(f.value))
        return str(f.value)

    def txns(self) -> list[dict]:
        out = []
        for t in self.transactions:
            ok = t["verified"]
            out.append({**t, "amount": Decimal(str(t["amount"])) if t["amount"] is not None else None,
                        "posted": date.fromisoformat(str(t["posted"])) if t["posted"] is not None else None, "verified": ok})
        return out
