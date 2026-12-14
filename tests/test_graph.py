from fastapi.testclient import TestClient
from langgraph.types import Command

from uwagent.evaluate import regression, run
from uwagent.graph import build
from uwagent.llm import RuleProvider
from uwagent.synth import DEFECTS, case, corpus


def _run(c, app=None):
    app = app or build(RuleProvider())
    cfg = {"configurable": {"thread_id": c["case_id"]}}
    return app, cfg, app.invoke({"application": c["application"], "documents": c["documents"]}, cfg)


def _codes(out):
    return {f["code"] for f in out["findings"] if f["severity"] == "fail"}


def test_clean_file_is_cleared_without_a_human():
    _, _, out = _run(case(0, "clean"))
    assert "__interrupt__" not in out and out["status"] == "documents_verified"
    assert not _codes(out) and float(out["income"]["qualifying_monthly"]) > 0
    assert [t["node"] for t in out["trace"]][:1] == ["intake"] and out["trace"][-1]["by"] == "agent"


def test_each_defect_routes_to_review_with_the_right_reason():
    expected = {"altered_balance": "balance_does_not_reconcile", "inflated_paystub": "income_exceeds_history",
                "injection": "prompt_injection", "wrong_person": "name_mismatch", "stale_paystub": "stale_paystub"}
    for i, (defect, code) in enumerate(expected.items(), 1):
        _, _, out = _run(case(i, defect))
        assert "__interrupt__" in out, defect
        assert code in _codes(out), (defect, _codes(out))


def test_review_resumes_from_the_checkpoint():
    app, cfg, out = _run(case(2, "altered_balance"))
    req = out["__interrupt__"][0].value
    assert "documents_verified" in req["allowed_decisions"]
    done = app.invoke(Command(resume={"reviewer": "u.lee", "decision": "request_documents", "note": "send original PDF"}), cfg)
    assert done["status"] == "request_documents" and done["trace"][-1]["by"] == "u.lee"


def test_eval_harness_on_rule_provider():
    res = run(corpus(24), RuleProvider())
    assert res["review_recall_on_defects"] == 1.0
    assert res["clean_auto_cleared"] == 1.0
    assert res["citation_verified_rate"] > 0.9
    assert set(res["routed_to_review_by_defect"]) == set(DEFECTS)
    assert regression({**res, "field_accuracy_mean": 0.5}, _baseline(res)) != []


def _baseline(res):
    import json
    import tempfile
    from pathlib import Path

    p = Path(tempfile.mkdtemp()) / "b.json"
    p.write_text(json.dumps(res))
    return p


def test_api_submit_and_review(monkeypatch):
    import uwagent.api as api

    c = TestClient(api.app)
    bad = case(4, "wrong_person")
    r = c.post("/applications", json={**bad["application"], "documents": bad["documents"]})
    assert r.status_code == 201 and r.json()["status"] == "awaiting_review"
    aid = r.json()["application_id"]
    assert c.post(f"/applications/{aid}/review", json={"reviewer": "x", "decision": "approve_loan"}).status_code == 422
    done = c.post(f"/applications/{aid}/review", json={"reviewer": "u.lee", "decision": "refer_to_underwriter"}).json()
    assert done["status"] == "refer_to_underwriter"
    assert c.post(f"/applications/{aid}/review", json={"reviewer": "u.lee", "decision": "documents_verified"}).status_code == 409
    assert c.get("/applications/nope").status_code == 404
