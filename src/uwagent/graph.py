"""The underwriting agent as a LangGraph state machine.

    intake -> (fan-out per document) extract -> check -> route -> finalize
                                                           \\-> human_review (interrupt) -> finalize

* intake normalises each document, scans it for injected instructions and classifies it;
* extract runs once per document in parallel (``Send``) and appends to ``extractions``;
* check computes qualifying income from verified fields only and runs the cross-document checks;
* route clears a file only when every required field is verified and nothing is ``fail`` or injected;
  anything else pauses at ``human_review`` with a checkpoint, and resumes with the reviewer's decision.

Every node appends to ``trace`` (node, tokens, notes): the audit record of what the agent did.
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import checks as checks_mod
from .documents import Document, classify
from .extract import extract
from .guard import scan
from .income import compute
from .llm import Provider
from .schemas import Extraction

REVIEW_DECISIONS = ("documents_verified", "request_documents", "refer_to_underwriter")


class State(TypedDict, total=False):
    application: dict
    documents: list[dict]
    intake: Annotated[list[dict], operator.add]
    extractions: Annotated[list[dict], operator.add]
    income: dict
    findings: list[dict]
    status: str
    review: dict
    trace: Annotated[list[dict], operator.add]


def _doc(d: dict) -> Document:
    return Document(d["doc_id"], d["pages"], d.get("declared_type"))


def build(provider: Provider, checkpointer: Any | None = None):
    def intake(state: State) -> dict:
        out = []
        for d in state["documents"]:
            doc = _doc(d)
            dtype, score = classify(doc)
            out.append({"doc_id": doc.doc_id, "doc_type": dtype, "class_score": score, "sha256": doc.sha256, "injection": scan(doc)})
        return {"intake": out, "trace": [{"node": "intake", "documents": len(out),
                                          "types": {i["doc_id"]: i["doc_type"] for i in out}}]}

    def fan_out(state: State) -> list[Send]:
        by_id = {d["doc_id"]: d for d in state["documents"]}
        sends = [Send("extract_one", {"document": by_id[i["doc_id"]], "meta": i}) for i in state["intake"] if i["doc_type"] != "unknown"]
        return sends or ["check"]

    def extract_one(payload: dict) -> dict:
        t0 = time.perf_counter()
        meta = payload["meta"]
        ex, usage = extract(_doc(payload["document"]), meta["doc_type"], provider, meta["injection"])
        return {"extractions": [ex.model_dump(mode="json")],
                "trace": [{"node": "extract", "doc_id": meta["doc_id"], "provider": provider.name, "input_tokens": usage.input_tokens,
                           "output_tokens": usage.output_tokens, "ms": round((time.perf_counter() - t0) * 1000, 1),
                           "unverified": [n for n, f in ex.fields.items() if not f.verified]}]}

    def check(state: State) -> dict:
        exs = {e["doc_id"]: Extraction.model_validate(e) for e in state.get("extractions", [])}
        first = lambda t: next((e for e in exs.values() if e.doc_type == t), None)  # noqa: E731
        inc = compute(first("paystub"), first("w2"))
        findings = [f.to_dict() for f in checks_mod.run(exs, state["application"], inc)]
        for i in state["intake"]:
            if i["injection"]:
                findings.append({"code": "prompt_injection", "severity": "fail",
                                 "message": f"{i['doc_id']}: instruction-like text in the document (withheld from the model)",
                                 "evidence": [h["line_id"] for h in i["injection"]]})
            if i["doc_type"] == "unknown":
                findings.append({"code": "unclassified_document", "severity": "fail", "message": f"{i['doc_id']}: document type not recognised",
                                 "evidence": []})
        income = {k: (str(v) if v is not None else None) for k, v in inc.__dict__.items()}
        return {"income": income, "findings": findings,
                "trace": [{"node": "check", "findings": {s: sum(f["severity"] == s for f in findings) for s in ("fail", "warn", "info")}}]}

    def route(state: State) -> str:
        return "human_review" if any(f["severity"] == "fail" for f in state["findings"]) or not state["income"].get("qualifying_monthly") \
            else "finalize"

    def human_review(state: State) -> dict:
        decision = interrupt({"reason": "findings need a person", "findings": state["findings"], "income": state["income"],
                              "allowed_decisions": REVIEW_DECISIONS})
        if decision.get("decision") not in REVIEW_DECISIONS or not decision.get("reviewer"):
            raise ValueError(f"review needs a reviewer and one of {REVIEW_DECISIONS}")
        return {"review": decision, "trace": [{"node": "human_review", "reviewer": decision["reviewer"], "decision": decision["decision"]}]}

    def finalize(state: State) -> dict:
        review = state.get("review")
        status = review["decision"] if review else "documents_verified"
        return {"status": status, "trace": [{"node": "finalize", "status": status, "by": review["reviewer"] if review else "agent"}]}

    g = StateGraph(State)
    g.add_node("intake", intake)
    g.add_node("extract_one", extract_one)
    g.add_node("check", check)
    g.add_node("human_review", human_review)
    g.add_node("finalize", finalize)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", fan_out, ["extract_one", "check"])
    g.add_edge("extract_one", "check")
    g.add_conditional_edges("check", route, ["human_review", "finalize"])
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
