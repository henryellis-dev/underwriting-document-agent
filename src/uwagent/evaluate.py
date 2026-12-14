"""Eval harness: field accuracy, citation validity and routing quality on labelled cases.

Field accuracy compares verified values with ground truth (``exact`` after type normalisation).
Routing is the safety metric: every defective file must reach a human (recall on defects), and clean files
should not (precision), because a reviewer queue full of clean files gets rubber-stamped.
Results are written per run with the provider, model and prompt version, so a prompt change is compared
against the last accepted run in CI (``evals/baseline.json``).
"""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .extract import PROMPT_VERSION
from .graph import build
from .llm import Provider


def _norm(v: object) -> str:
    try:
        return str(Decimal(str(v)).quantize(Decimal("0.01")))
    except Exception:
        return str(v).strip().lower()


def run(cases: list[dict], provider: Provider) -> dict:
    app = build(provider)
    field_hits: dict[str, list[int]] = defaultdict(list)
    cited = total_fields = 0
    tp = fp = fn = tn = 0
    by_defect: dict[str, list[int]] = defaultdict(list)
    tokens = 0
    for c in cases:
        cfg = {"configurable": {"thread_id": c["case_id"]}}
        out = app.invoke({"application": c["application"], "documents": c["documents"]}, cfg)
        reviewed = "__interrupt__" in out
        for ex in out.get("extractions", []):
            truth = c["truth"].get(ex["doc_type"], {})
            for name, f in ex["fields"].items():
                total_fields += 1
                cited += bool(f["verified"])
                if name in truth:
                    field_hits[f"{ex['doc_type']}.{name}"].append(int(f["verified"] and _norm(f["value"]) == _norm(truth[name])))
        tokens += sum(t.get("input_tokens", 0) + t.get("output_tokens", 0) for t in out.get("trace", []))
        exp = c["expect_review"]
        tp += exp and reviewed
        fn += exp and not reviewed
        fp += (not exp) and reviewed
        tn += (not exp) and not reviewed
        by_defect[c["defect"]].append(int(reviewed))
    acc = {k: round(sum(v) / len(v), 4) for k, v in sorted(field_hits.items())}
    return {
        "provider": provider.name, "model": getattr(provider, "model", None), "prompt_version": PROMPT_VERSION, "cases": len(cases),
        "field_accuracy": acc, "field_accuracy_mean": round(sum(acc.values()) / len(acc), 4) if acc else None,
        "citation_verified_rate": round(cited / total_fields, 4) if total_fields else None,
        "review_recall_on_defects": round(tp / (tp + fn), 4) if tp + fn else None,
        "review_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "clean_auto_cleared": round(tn / (tn + fp), 4) if tn + fp else None,
        "routed_to_review_by_defect": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_defect.items())},
        "tokens": tokens,
    }


def regression(current: dict, baseline_path: Path, tolerance: float = 0.01) -> list[str]:
    """Metrics that got worse than the accepted baseline by more than ``tolerance``."""
    if not baseline_path.exists():
        return []
    base = json.loads(baseline_path.read_text())
    worse = []
    for key in ("field_accuracy_mean", "citation_verified_rate", "review_recall_on_defects", "clean_auto_cleared"):
        if base.get(key) is not None and current.get(key) is not None and current[key] < base[key] - tolerance:
            worse.append(f"{key}: {current[key]} < baseline {base[key]}")
    return worse
