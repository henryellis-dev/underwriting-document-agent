"""Underwriting document API (port 8700).

* ``POST /applications``                 run the agent on a file; returns the result or the review request
* ``GET /applications/{id}``             current state: extractions, income, findings, status, trace
* ``POST /applications/{id}/review``     a reviewer's decision; resumes the paused graph
"""

from __future__ import annotations

import uuid
from datetime import date

from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from .graph import REVIEW_DECISIONS, build
from .llm import from_env


class DocumentIn(BaseModel):
    doc_id: str
    declared_type: str | None = None
    pages: list[str] = Field(min_length=1, max_length=50)


class ApplicationIn(BaseModel):
    applicant_name: str
    stated_monthly_income: float | None = None
    application_date: date
    documents: list[DocumentIn] = Field(min_length=1, max_length=20)


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1)
    decision: str
    note: str | None = None


app = FastAPI(title="underwriting-document-agent", version="0.1.0")
graph = build(from_env())


def _view(thread: str) -> dict:
    snap = graph.get_state({"configurable": {"thread_id": thread}})
    if not snap.values:
        raise HTTPException(404, "no such application")
    v = snap.values
    pending = [i.value for t in snap.tasks for i in t.interrupts]
    return {"application_id": thread, "status": v.get("status") or ("awaiting_review" if pending else "running"),
            "income": v.get("income"), "findings": v.get("findings", []), "extractions": v.get("extractions", []),
            "review_request": pending[0] if pending else None, "trace": v.get("trace", [])}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/applications", status_code=201)
def submit(body: ApplicationIn) -> dict:
    thread = f"app-{uuid.uuid4().hex[:12]}"
    application = body.model_dump(mode="json", exclude={"documents"})
    graph.invoke({"application": application, "documents": [d.model_dump() for d in body.documents]},
                 {"configurable": {"thread_id": thread}})
    return _view(thread)


@app.get("/applications/{application_id}")
def get(application_id: str) -> dict:
    return _view(application_id)


@app.post("/applications/{application_id}/review")
def review(application_id: str, body: ReviewIn) -> dict:
    if body.decision not in REVIEW_DECISIONS:
        raise HTTPException(422, f"decision must be one of {REVIEW_DECISIONS}")
    view = _view(application_id)
    if view["review_request"] is None:
        raise HTTPException(409, "application is not waiting for review")
    graph.invoke(Command(resume=body.model_dump()), {"configurable": {"thread_id": application_id}})
    return _view(application_id)
