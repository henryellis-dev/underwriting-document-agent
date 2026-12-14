"""Cross-document checks: does the file tell one consistent story?

Each check returns findings with a severity and the line ids that support it, so a reviewer jumps
straight to the evidence. ``fail`` findings always route to a human; the agent never declines a file on its
own (an adverse action needs a person and a stated reason).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from .income import PERIODS, Income
from .schemas import Extraction

TOL = Decimal("0.01")


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str           # info | warn | fail
    message: str
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _tokens(s: str | None) -> set[str]:
    stop = {"llc", "inc", "co", "corp", "company", "the", "ltd", "lp"}
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in stop}


def similar(a: str | None, b: str | None) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def _ev(*fields) -> list[str]:
    return [f.line_id for f in fields if f is not None and f.line_id]


def run(docs: dict[str, Extraction], application: dict, income: Income) -> list[Finding]:
    out: list[Finding] = []
    stubs = [e for e in docs.values() if e.doc_type == "paystub"]
    stmts = [e for e in docs.values() if e.doc_type == "bank_statement"]
    w2s = [e for e in docs.values() if e.doc_type == "w2"]
    applied = date.fromisoformat(application["application_date"])
    applicant = application.get("applicant_name")

    for e in docs.values():
        missing = [n for n, f in e.fields.items() if not f.verified and f.issue != "not found" or
                   (f.issue == "not found" and n in _required(e.doc_type))]
        if missing:
            out.append(Finding("unverified_fields", "fail", f"{e.doc_id}: {', '.join(sorted(missing))} could not be verified against the page",
                               [e.fields[n].line_id for n in missing if e.fields[n].line_id]))

    for s in stubs:
        f = s.fields
        gross, net, pay_date = s.get("gross_pay"), s.get("net_pay"), s.get("pay_date")
        if gross is not None and net is not None:
            if net > gross:
                out.append(Finding("net_exceeds_gross", "fail", f"{s.doc_id}: net pay {net} exceeds gross {gross}", _ev(f["gross_pay"], f["net_pay"])))
            elif not Decimal("0.5") <= net / gross <= Decimal("0.95"):
                out.append(Finding("withholding_unusual", "warn", f"{s.doc_id}: net is {net / gross:.0%} of gross", _ev(f["gross_pay"], f["net_pay"])))
        if pay_date is not None:
            if (applied - pay_date).days > 30:
                out.append(Finding("stale_paystub", "fail", f"{s.doc_id}: paid {pay_date}, more than 30 days before the application", _ev(f["pay_date"])))
            if pay_date.weekday() >= 5:
                out.append(Finding("weekend_pay_date", "warn", f"{s.doc_id}: pay date {pay_date} is a weekend", _ev(f["pay_date"])))
        freq, ytd, end = s.get("pay_frequency"), s.get("ytd_gross"), s.get("pay_period_end")
        if gross is not None and freq in PERIODS and ytd is not None and end is not None:
            expected = gross * PERIODS[freq] * Decimal(end.timetuple().tm_yday) / 365
            if expected and abs(ytd - expected) / expected > Decimal("0.15"):
                out.append(Finding("ytd_inconsistent", "warn",
                                   f"{s.doc_id}: YTD gross {ytd} vs about {expected:.0f} implied by {freq} pay of {gross}",
                                   _ev(f["ytd_gross"], f["gross_pay"])))
        for w in w2s:
            if similar(s.get("employer_name"), w.get("employer_name")) < 0.5:
                out.append(Finding("employer_mismatch", "warn", f"paystub employer {s.get('employer_name')!r} vs W-2 {w.get('employer_name')!r}",
                                   _ev(f["employer_name"], w.fields["employer_name"])))
        if applicant and similar(applicant, s.get("employee_name")) < 0.5:
            out.append(Finding("name_mismatch", "fail", f"{s.doc_id}: employee {s.get('employee_name')!r} is not the applicant", _ev(f["employee_name"])))

    for b in stmts:
        f = b.fields
        opening, closing = b.get("opening_balance"), b.get("closing_balance")
        all_txns = b.txns()
        txns = [t for t in all_txns if t["verified"]]
        if len(txns) < len(all_txns):
            out.append(Finding("unverified_transactions", "fail", f"{b.doc_id}: {len(all_txns) - len(txns)} transactions not on their cited lines",
                               [t["line_id"] for t in all_txns if not t["verified"]]))
        if opening is not None and closing is not None:
            net = sum((t["amount"] if t["direction"] == "credit" else -t["amount"] for t in txns), Decimal(0))
            if abs(opening + net - closing) > TOL:
                out.append(Finding("balance_does_not_reconcile", "fail",
                                   f"{b.doc_id}: opening {opening} + transactions {net} = {opening + net}, statement says {closing}",
                                   _ev(f["opening_balance"], f["closing_balance"])))
        if applicant and similar(applicant, b.get("account_holder")) < 0.5:
            out.append(Finding("name_mismatch", "fail", f"{b.doc_id}: account holder {b.get('account_holder')!r} is not the applicant",
                               _ev(f["account_holder"])))
        for t in txns:
            if t["direction"] == "debit" and re.search(r"\bnsf\b|overdraft|returned item", t["description"], re.I):
                out.append(Finding("nsf_activity", "warn", f"{b.doc_id}: {t['description']} {t['amount']}", [t["line_id"]]))
        employers = [s.get("employer_name") for s in stubs]
        nets = {s.get("net_pay") for s in stubs if s.get("net_pay") is not None}
        payroll = [t for t in txns if t["direction"] == "credit" and any(similar(e, t["description"]) > 0 for e in employers)]
        if stubs and nets and not any(t["amount"] in nets for t in payroll):
            out.append(Finding("net_pay_not_deposited", "warn", f"{b.doc_id}: no deposit matches paystub net pay {sorted(map(str, nets))}",
                               [t["line_id"] for t in payroll]))
        if income.qualifying_monthly:
            threshold = income.qualifying_monthly / 2
            for t in txns:
                if t["direction"] == "credit" and t not in payroll and t["amount"] > threshold:
                    out.append(Finding("large_deposit", "warn",
                                       f"{b.doc_id}: deposit {t['amount']} ({t['description']}) exceeds 50% of monthly income; source it",
                                       [t["line_id"]]))
        end = b.get("period_end")
        if end is not None and applied - end > timedelta(days=45):
            out.append(Finding("stale_statement", "fail", f"{b.doc_id}: statement ends {end}, more than 45 days before the application",
                               _ev(f["period_end"])))

    stated = application.get("stated_monthly_income")
    if stated is not None and income.qualifying_monthly is not None and Decimal(str(stated)) > income.qualifying_monthly * Decimal("1.10"):
        out.append(Finding("stated_income_unsupported", "warn",
                           f"stated {stated}/month; documents support {income.qualifying_monthly}/month ({income.basis})"))
    cur, hist = income.current_monthly, [x for x in (income.ytd_monthly, income.prior_year_monthly) if x]
    if cur and hist and all(cur > h * Decimal("1.25") for h in hist):
        out.append(Finding("income_exceeds_history", "fail",
                           f"current pay implies {cur}/month, more than 25% above year-to-date and prior-year income {sorted(map(str, hist))}; "
                           "verify employment and any raise with the employer",
                           [s.fields["gross_pay"].line_id for s in stubs if s.fields["gross_pay"].line_id]))
    if income.trend is not None and income.trend < Decimal("-0.10"):
        out.append(Finding("declining_income", "warn", f"year-to-date income is {income.trend:.1%} versus the prior-year W-2"))
    if not stubs:
        out.append(Finding("missing_paystub", "fail", "no paystub in the file"))
    return out


def _required(doc_type: str) -> set[str]:
    from .schemas import SCHEMAS

    return {n for n, (_k, req, _a) in SCHEMAS[doc_type].items() if req}
