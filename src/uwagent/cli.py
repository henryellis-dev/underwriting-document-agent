"""uwagent CLI: synth | run | eval | serve. The provider comes from UW_PROVIDER (rules | anthropic | bedrock | openai)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="uwagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="write labelled synthetic loan files as JSON")
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--out", type=Path, default=Path("evals/cases.json"))
    r = sub.add_parser("run", help="run the agent on one case file (JSON with application + documents)")
    r.add_argument("case", type=Path)
    e = sub.add_parser("eval", help="field accuracy, citation validity and routing on labelled cases")
    e.add_argument("--cases", type=Path, default=None)
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--baseline", type=Path, default=Path("evals/baseline.json"))
    e.add_argument("--write-baseline", action="store_true")
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8700)
    a = p.parse_args(argv)

    from .llm import from_env

    if a.cmd == "synth":
        from .synth import corpus

        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(corpus(a.n), indent=2))
        print(json.dumps({"cases": a.n, "out": str(a.out)}))
    elif a.cmd == "run":
        from .graph import build

        c = json.loads(a.case.read_text())
        out = build(from_env()).invoke({"application": c["application"], "documents": c["documents"]},
                                       {"configurable": {"thread_id": c.get("case_id", "cli")}})
        print(json.dumps({"status": out.get("status", "awaiting_review"), "income": out.get("income"), "findings": out.get("findings")},
                         indent=2, default=str))
    elif a.cmd == "eval":
        from .evaluate import regression, run
        from .synth import corpus

        cases = json.loads(a.cases.read_text()) if a.cases else corpus(a.n)
        res = run(cases, from_env())
        print(json.dumps(res, indent=2))
        if a.write_baseline:
            a.baseline.write_text(json.dumps(res, indent=2) + "\n")
        elif worse := regression(res, a.baseline):
            print("\n".join(["regression against baseline:", *worse]), file=sys.stderr)
            sys.exit(1)
    else:
        import uvicorn

        uvicorn.run("uwagent.api:app", host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
