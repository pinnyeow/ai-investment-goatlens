"""A number the website cannot send (NaN or infinity) must never be published.

On Dec 16 2026 Yahoo returned an incomplete latest price row, the past-year
return became NaN for 584 of 591 companies, and every analysis returned 500.
Now such a night is held back (yesterday's data stays live) and the failure
email names the field and the companies.
"""

import json
import math

import pandas as pd

from conftest import QUALITY_COMPANY, company
from lens import build, data
from lens.build import publish_problems
from test_build_gate import GOOD


def run_build(monkeypatch, tmp_path, companies, yesterday=None):
    def fake_fetch(ticker, market=None):
        return companies[ticker]

    monkeypatch.setattr(data, "fetch_company", fake_fetch)
    monkeypatch.setattr(data, "fetch_market_returns", lambda: None)
    (tmp_path / "snapshots").mkdir(parents=True, exist_ok=True)
    for ticker, snapshot in (yesterday or {}).items():
        (tmp_path / "snapshots" / f"{ticker}.json").write_text(json.dumps(snapshot))
    return build.build(list(companies), tmp_path, pause=0)


def good_snapshot(ticker):
    return build.analyze(company(ticker=ticker))


def test_a_nan_metric_keeps_yesterdays_snapshot_and_is_reported(monkeypatch, tmp_path):
    bad = company(metrics=dict(QUALITY_COMPANY, realized_total_return_252d=float("nan")), ticker="AAPL")
    yesterday = good_snapshot("AAPL")
    report = run_build(monkeypatch, tmp_path, {"AAPL": bad}, {"AAPL": yesterday})

    assert report["invalid"] == ["AAPL: metrics.realized_total_return_252d is nan"]
    on_disk = json.loads((tmp_path / "snapshots" / "AAPL.json").read_text())
    assert on_disk["metrics"]["realized_total_return_252d"] == yesterday["metrics"]["realized_total_return_252d"]
    assert on_disk["stale"] is True


def test_every_published_file_is_strict_json(monkeypatch, tmp_path):
    bad = company(metrics=dict(QUALITY_COMPANY, beta=float("inf")), ticker="KO")
    run_build(monkeypatch, tmp_path, {"AAPL": company(ticker="AAPL"), "KO": bad})
    for path in tmp_path.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_bad_data_left_over_from_yesterday_is_also_reported(monkeypatch, tmp_path):
    yesterday = good_snapshot("AAPL")
    yesterday["metrics"]["realized_total_return_252d"] = float("nan")

    def fail(ticker, market=None):
        raise RuntimeError("Yahoo timeout")

    monkeypatch.setattr(data, "fetch_company", fail)
    monkeypatch.setattr(data, "fetch_market_returns", lambda: None)
    (tmp_path / "snapshots").mkdir(parents=True)
    (tmp_path / "snapshots" / "AAPL.json").write_text(json.dumps(yesterday))
    report = build.build(["AAPL"], tmp_path, pause=0)
    assert report["invalid"] == ["AAPL: metrics.realized_total_return_252d is nan"]


def test_a_clean_night_reports_nothing_invalid(monkeypatch, tmp_path):
    report = run_build(monkeypatch, tmp_path, {"AAPL": company(ticker="AAPL")})
    assert report["invalid"] == []


def test_any_invalid_number_holds_back_the_whole_night():
    report = dict(GOOD, invalid=[f"T{i}: metrics.realized_total_return_252d is nan" for i in range(584)])
    assert publish_problems(report, min_fresh_rate=0.8) == [
        "584 companies have numbers the website cannot show, e.g. "
        "T0: metrics.realized_total_return_252d is nan; T1: metrics.realized_total_return_252d is nan; "
        "T2: metrics.realized_total_return_252d is nan"
    ]


def test_one_invalid_company_is_enough_to_hold_back():
    report = dict(GOOD, invalid=["AAPL: metrics.beta is inf"])
    assert publish_problems(report, min_fresh_rate=0.8) == [
        "1 company has numbers the website cannot show, e.g. AAPL: metrics.beta is inf"
    ]


def test_past_year_return_ignores_yahoos_incomplete_latest_row():
    days = pd.bdate_range("2025-01-01", periods=300)
    closes = [100.0 + i for i in range(300)]
    closes[-1] = float("nan")  # what Yahoo returned for Dec 15 2026
    history = pd.DataFrame({"Adj Close": closes}, index=days)
    value = data.one_year_return(history)
    assert math.isfinite(value)
    assert value == closes[-2] / closes[-254] - 1


def test_past_year_return_needs_a_full_year_of_complete_prices():
    days = pd.bdate_range("2025-01-01", periods=253)
    closes = [100.0] * 253
    closes[-1] = float("nan")
    assert data.one_year_return(pd.DataFrame({"Adj Close": closes}, index=days)) is None
