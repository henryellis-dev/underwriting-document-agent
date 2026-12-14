"""Documents as numbered lines: the unit the model cites and the verifier checks.

Input is the text layer of each page (from the OCR or PDF text step upstream). Every line gets a stable
global id ``p<page>:l<line>``; the model may only point at ids, never paraphrase a location, so a citation
can be checked mechanically against the source.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

DOC_TYPES = ("paystub", "bank_statement", "w2", "unknown")

_SIGNALS = {
    "paystub": (r"earnings statement", r"pay ?stub", r"net pay", r"ytd gross", r"pay period"),
    "bank_statement": (r"statement period", r"opening balance", r"closing balance", r"account ending"),
    "w2": (r"\bw-2\b", r"wage and tax statement", r"wages, tips"),
}


@dataclass(frozen=True)
class Line:
    id: str
    page: int
    number: int
    text: str


@dataclass
class Document:
    doc_id: str
    pages: list[str]
    declared_type: str | None = None
    lines: list[Line] = field(init=False)

    def __post_init__(self) -> None:
        self.lines = [Line(f"p{p}:l{n}", p, n, t.rstrip()) for p, page in enumerate(self.pages, 1)
                      for n, t in enumerate(page.splitlines(), 1) if t.strip()]

    @property
    def sha256(self) -> str:
        return hashlib.sha256("\f".join(self.pages).encode()).hexdigest()

    def line(self, line_id: str) -> Line | None:
        return next((ln for ln in self.lines if ln.id == line_id), None)

    def numbered(self) -> str:
        return "\n".join(f"[{ln.id}] {ln.text}" for ln in self.lines)


def classify(doc: Document) -> tuple[str, float]:
    """Rule-first classification; the score is the share of the winning type's signals present."""
    text = "\n".join(doc.pages).lower()
    scores = {t: sum(bool(re.search(p, text)) for p in pats) / len(pats) for t, pats in _SIGNALS.items()}
    best = max(scores, key=scores.get)
    if doc.declared_type in DOC_TYPES and doc.declared_type != "unknown" and scores[doc.declared_type] >= 0.25:
        return doc.declared_type, scores[doc.declared_type]
    return (best, scores[best]) if scores[best] >= 0.5 else ("unknown", scores[best])
