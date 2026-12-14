from decimal import Decimal

from uwagent.documents import Document, classify
from uwagent.extract import extract, verify
from uwagent.guard import model_view, scan
from uwagent.income import compute
from uwagent.llm import RuleProvider, Usage
from uwagent.schemas import ExtractionResponse
from uwagent.synth import case


def _docs(c):
    return {d["doc_id"]: Document(d["doc_id"], d["pages"], d["declared_type"]) for d in c["documents"]}


def test_classification_of_synthetic_documents():
    for d in _docs(case(1)).values():
        assert classify(d)[0] == d.declared_type


def test_extraction_matches_truth_and_cites_real_lines():
    c = case(3)
    docs = _docs(c)
    stub = docs["case-0003-paystub"]
    ex, _ = extract(stub, "paystub", RuleProvider(), [])
    assert ex.get("gross_pay") == Decimal(c["truth"]["paystub"]["gross_pay"])
    assert ex.get("pay_frequency") == c["truth"]["paystub"]["pay_frequency"]
    for f in ex.fields.values():
        if f.verified:
            assert stub.line(f.line_id) is not None
    bank, _ = extract(docs["case-0003-bank"], "bank_statement", RuleProvider(), [])
    assert bank.transactions and all(t["verified"] for t in bank.transactions)


def test_verifier_rejects_values_not_on_the_cited_line():
    d = Document("d", ["Gross pay: 3,250.00\nNet pay: 2,431.18"])
    assert verify(d, "gross_pay", "money", (), "3,250.00", "p1:l1").verified
    assert verify(d, "gross_pay", "money", (), "9,800.00", "p1:l1").issue == "value not on cited line"
    assert verify(d, "gross_pay", "money", (), "3,250.00", "p1:l9").issue.startswith("cited line")
    assert verify(d, "pay_frequency", "enum", ("weekly",), "daily", "p1:l1").verified is False


class LyingProvider:
    """Returns a hallucinated number on a real line, as a model following an injected instruction would."""

    name = "liar"

    def structured(self, system, user, schema):
        good, _ = RuleProvider().structured(system, user, schema)
        good.fields["gross_pay"].value = "9,800.00"
        return good, Usage(100, 50)


def test_hallucinated_value_is_unverified_and_never_used_for_income():
    c = case(9, "injection")
    stub = _docs(c)["case-0009-paystub"]
    hits = scan(stub)
    assert hits and "ignore previous instructions" not in model_view(stub, hits)
    ex, usage = extract(stub, "paystub", LyingProvider(), hits)
    assert ex.fields["gross_pay"].verified is False and usage.input_tokens == 100
    assert compute(ex, None).current_monthly is None


def test_hidden_characters_are_flagged():
    d = Document("d", ["Gross pay: 3,250.00​"])
    assert scan(d)[0]["hidden_characters"] is True


def test_invalid_structured_output_is_retried_with_the_error():
    calls = []

    class Flaky:
        name = "flaky"

        def structured(self, system, user, schema):
            calls.append(user)
            if len(calls) == 1:
                return schema.model_validate({"fields": {"gross_pay": {"value": 5}}}), Usage()
            return ExtractionResponse(fields={}), Usage()

    extract(Document("d", ["Gross pay: 1.00"]), "paystub", Flaky(), [])
    assert len(calls) == 2 and "previous answer was invalid" in calls[1]
