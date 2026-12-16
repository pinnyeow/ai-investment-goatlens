"""Nightly build: fetch every covered company, score the five investors, write JSON.

    python -m lens.build --out ../snapshots                 # whole universe
    python -m lens.build --out /tmp/snap --tickers AAPL,KO  # a few tickers

If a ticker fails tonight, its previous snapshot (if any) is kept and marked
stale, so a bad night at Yahoo never takes a company off the site. If the whole
night is clearly worse than normal (see publish_problems), the build exits
non-zero so nothing is published and yesterday's data stays live.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from lens.investors import INVESTORS, consensus, evaluate_investor, moat_trend

UNIVERSE_FILE = Path(__file__).with_name("universe.txt")
SCHEMA_VERSION = 1


def load_universe() -> List[str]:
    tickers = []
    for line in UNIVERSE_FILE.read_text().splitlines():
        line = line.split("#", 1)[0].strip().upper()
        if line and line not in tickers:
            tickers.append(line)
    return tickers


def earnings_streak(history: List[Dict]) -> Dict:
    known = [q for q in history if q["beat_miss"] in ("beat", "miss", "inline")]
    counts = Counter(q["beat_miss"] for q in known)
    streak_type, streak = "unknown", 0
    if known:
        streak_type = known[0]["beat_miss"]
        for quarter in known:
            if quarter["beat_miss"] != streak_type:
                break
            streak += 1
    summary = (
        f"{streak_type.capitalize()} {streak} quarter{'s' if streak != 1 else ''} in a row"
        if known else "No earnings history"
    )
    return {
        "streak_type": streak_type, "streak_count": streak, "beats": counts["beat"],
        "misses": counts["miss"], "inline": counts["inline"], "total": len(known), "summary": summary,
    }


def analyze(company: Dict) -> Dict:
    """Turn fetched company data into the snapshot the website serves."""
    metrics = company["metrics"]
    not_applicable = dict(company.get("not_applicable", {}))
    results = [evaluate_investor(investor_id, metrics, not_applicable) for investor_id in INVESTORS]
    complete = sum(r["status"] == "complete" for r in results)
    return {
        "schema_version": SCHEMA_VERSION,
        "ticker": company["ticker"],
        "company_name": company["company_name"],
        "sector": company["sector"],
        "industry": company["industry"],
        "currency": company["currency"],
        "is_financial": company["is_financial"],
        "not_applicable": not_applicable,
        "financial_currency": company.get("financial_currency", company["currency"]),
        "fx_rate_used": company.get("fx_rate_used"),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stale": False,
        "data_status": {
            "source": "Yahoo Finance",
            "price_as_of": company["price_as_of"],
            "fiscal_year_end": company["fiscal_year_end"],
            "statement_years": company["statement_years"],
        },
        "metrics": metrics,
        "agent_results": results,
        "completed_analyses": complete,
        "requested_analyses": len(results),
        "moat_trend": moat_trend(metrics),
        **consensus(results),
        "earnings_history": company["earnings_history"],
        "earnings_streak": earnings_streak(company["earnings_history"]),
        "next_earnings_date": company["next_earnings_date"],
        "prices": company["prices"],
    }


def invalid_numbers(value: Any, where: str = "") -> List[str]:
    """Paths of NaN/infinite numbers, which the website cannot send as JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return [f"{where} is {value}"]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in invalid_numbers(v, f"{where}.{k}" if where else str(k))]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in invalid_numbers(v, f"{where}[{i}]")]
    return []


def _write(path: Path, snapshot: Dict) -> None:
    # allow_nan=False: the same strict JSON the website sends, so a bad number fails here, not live.
    path.write_text(json.dumps(snapshot, separators=(",", ":"), allow_nan=False))


def build(tickers: List[str], out: Path, pause: float, prune: bool = False) -> Dict:
    from lens.data import fetch_company, fetch_market_returns

    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshots").mkdir(exist_ok=True)
    market = fetch_market_returns()
    fresh, stale, missing, invalid = [], [], [], []
    index = []
    for i, ticker in enumerate(tickers, 1):
        path = out / "snapshots" / f"{ticker}.json"
        try:
            snapshot = analyze(fetch_company(ticker, market))
            bad = invalid_numbers(snapshot)
            if bad:
                invalid.append(f"{ticker}: {', '.join(bad)}")
                raise ValueError(f"numbers the website cannot show: {', '.join(bad)}")
            _write(path, snapshot)
            fresh.append(ticker)
        except Exception as exc:  # keep yesterday's snapshot if there is one
            print(f"[{i}/{len(tickers)}] {ticker}: {type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)
            if not path.exists():
                missing.append(ticker)
                continue
            snapshot = json.loads(path.read_text())
            snapshot["stale"] = True
            bad = invalid_numbers(snapshot)
            if bad:  # yesterday is unusable too; the night is held back below
                invalid.append(f"{ticker}: {', '.join(bad)}")
            else:
                _write(path, snapshot)
            stale.append(ticker)
        index.append({
            "ticker": snapshot["ticker"],
            "name": snapshot["company_name"],
            "sector": snapshot["sector"],
            "complete": snapshot["completed_analyses"],
            "verdict": snapshot["consensus_verdict"] != "insufficient_data",
            "financial": snapshot.get("is_financial", False),
        })
        if i % 50 == 0:
            print(f"[{i}/{len(tickers)}] {len(fresh)} fresh, {len(stale)} stale, {len(missing)} missing")
        time.sleep(pause)

    if prune:
        keep = {f"{t}.json" for t in tickers}
        for path in (out / "snapshots").glob("*.json"):
            if path.name not in keep:
                path.unlink()

    covered = len(index)
    full = sum(1 for item in index if item["complete"] == len(INVESTORS))
    industrial = [item for item in index if not item["financial"]]
    industrial_full = sum(1 for item in industrial if item["complete"] == len(INVESTORS))
    report = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "universe": len(tickers),
        "covered": covered,
        "fresh": len(fresh),
        "stale": stale,
        "missing": missing,
        "invalid": invalid,
        "all_five_investors": full,
        "all_five_rate": round(full / covered, 3) if covered else 0,
        # Gates: every company gets a verdict; non-financial companies get all five
        # investors (banks and insurers legitimately skip some industrial checks).
        "verdict_rate": round(sum(item["verdict"] for item in index) / covered, 3) if covered else 0,
        "all_five_rate_non_financial": round(industrial_full / len(industrial), 3) if industrial else 0,
        "by_completed_count": dict(Counter(item["complete"] for item in index)),
    }
    (out / "index.json").write_text(
        json.dumps(sorted(index, key=lambda x: x["ticker"]), separators=(",", ":"), allow_nan=False))
    (out / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


# A night below these is not published: the job fails (GitHub emails the owner) and
# yesterday's data stays live. Same bar as the daily smoke test.
MIN_COVERED = 500  # full builds only; a --tickers sample is smaller by design
MIN_VERDICT_RATE = 0.98
MIN_ALL_FIVE_NON_FINANCIAL = 0.85


def publish_problems(report: Dict, min_fresh_rate: float, min_covered: int = 0) -> List[str]:
    """Reasons tonight's build is too degraded to publish (empty means publish)."""
    problems = []
    if report["covered"] < min_covered:
        problems.append(f"only {report['covered']} companies covered (need {min_covered})")
    if report["fresh"] < min_fresh_rate * report["universe"]:
        problems.append(
            f"only {report['fresh']} of {report['universe']} companies refreshed (need {min_fresh_rate:.0%})"
        )
    if report["verdict_rate"] < MIN_VERDICT_RATE:
        problems.append(
            f"only {report['verdict_rate']:.0%} of companies got a verdict (need {MIN_VERDICT_RATE:.0%})"
        )
    if report["all_five_rate_non_financial"] < MIN_ALL_FIVE_NON_FINANCIAL:
        problems.append(
            f"only {report['all_five_rate_non_financial']:.0%} of non-financial companies got all five "
            f"investors (need {MIN_ALL_FIVE_NON_FINANCIAL:.0%})"
        )
    if report.get("invalid"):
        bad = report["invalid"]
        who = "1 company has" if len(bad) == 1 else f"{len(bad)} companies have"
        problems.append(f"{who} numbers the website cannot show, e.g. " + "; ".join(bad[:3]))
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tickers", help="comma-separated; defaults to universe.txt")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds between tickers")
    parser.add_argument("--min-fresh-rate", type=float, default=0.8,
                        help="exit non-zero (so nothing is published) if fewer succeed tonight")
    args = parser.parse_args()
    tickers = args.tickers.upper().split(",") if args.tickers else load_universe()
    # A full build owns the snapshot folder, so it removes tickers dropped from universe.txt.
    report = build(tickers, args.out, args.pause, prune=not args.tickers)
    print(json.dumps(report, indent=2))
    problems = publish_problems(report, args.min_fresh_rate, 0 if args.tickers else MIN_COVERED)
    for problem in problems:
        # ::error:: shows the reason on the failed run and in GitHub's failure email.
        print(f"::error::Kept yesterday's data: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
