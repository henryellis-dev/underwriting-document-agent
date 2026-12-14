"""Qualifying monthly income from verified fields only, conservatively.

* current: gross per period x periods per year / 12;
* year-to-date: YTD gross / months elapsed to the period end (catches a recent raise or a stub
  that is not representative);
* prior year: W-2 wages / 12.

Qualifying income is the lower of current and YTD when they disagree by more than 5%; a decline of more
than 10% from the prior year is a finding, because a falling income needs an explanation, not an average.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from .schemas import Extraction

PERIODS = {"weekly": 52, "biweekly": 26, "semi-monthly": 24, "monthly": 12}
TWO = Decimal("0.01")


@dataclass(frozen=True)
class Income:
    current_monthly: Decimal | None
    ytd_monthly: Decimal | None
    prior_year_monthly: Decimal | None
    qualifying_monthly: Decimal | None
    basis: str
    trend: Decimal | None   # ytd vs prior year, as a ratio - 1


def _r(x: Decimal | None) -> Decimal | None:
    return x.quantize(TWO, ROUND_HALF_UP) if x is not None else None


def months_elapsed(end: date) -> Decimal:
    return Decimal(end.month - 1) + Decimal(end.day) / Decimal(30 if end.month != 2 else 28)


def compute(paystub: Extraction | None, w2: Extraction | None) -> Income:
    cur = ytd = prior = None
    if paystub:
        gross, freq, ytd_g, end = (paystub.get(k) for k in ("gross_pay", "pay_frequency", "ytd_gross", "pay_period_end"))
        if gross is not None and freq in PERIODS:
            cur = gross * PERIODS[freq] / 12
        if ytd_g is not None and end is not None:
            m = months_elapsed(end)
            ytd = ytd_g / m if m > 0 else None
    if w2 and w2.get("wages") is not None:
        prior = w2.get("wages") / 12
    if cur is not None and ytd is not None:
        if abs(cur - ytd) / max(cur, ytd) > Decimal("0.05"):
            q, basis = min(cur, ytd), "lower of current and year-to-date (they differ by more than 5%)"
        else:
            q, basis = cur, "current base pay, supported by year-to-date"
    elif cur is not None:
        q, basis = cur, "current base pay only (no verified year-to-date)"
    else:
        q, basis = None, "no verified income fields"
    trend = (ytd / prior - 1) if ytd is not None and prior else None
    return Income(_r(cur), _r(ytd), _r(prior), _r(q), basis, trend.quantize(Decimal("0.001")) if trend is not None else None)
