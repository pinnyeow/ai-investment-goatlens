"""The nightly build must not publish a night that is clearly worse than normal.

If it refuses, the job fails (GitHub emails the owner) and yesterday's data stays live.
"""

import sys
from pathlib import Path

import yaml

from lens import build

GOOD = {
    "universe": 591, "covered": 591, "fresh": 591,
    "verdict_rate": 1.0, "all_five_rate_non_financial": 0.983,
}
# The real report from the Dec 4 2026 build, when Yahoo dropped annual EPS.
NO_EPS_NIGHT = {
    "universe": 591, "covered": 591, "fresh": 591,
    "verdict_rate": 1.0, "all_five_rate_non_financial": 0.0,
}


def test_a_normal_night_publishes():
    assert build.publish_problems(GOOD, min_fresh_rate=0.8) == []


def test_a_night_without_eps_is_not_published():
    problems = build.publish_problems(NO_EPS_NIGHT, min_fresh_rate=0.8)
    assert problems == ["only 0% of non-financial companies got all five investors (need 85%)"]


def test_missing_verdicts_and_fetch_failures_are_not_published():
    report = dict(GOOD, fresh=300, verdict_rate=0.9)
    problems = build.publish_problems(report, min_fresh_rate=0.8)
    assert problems == [
        "only 300 of 591 companies refreshed (need 80%)",
        "only 90% of companies got a verdict (need 98%)",
    ]


def test_too_few_covered_companies_is_not_published():
    report = dict(GOOD, covered=480)
    assert build.publish_problems(report, min_fresh_rate=0.8, min_covered=500) == [
        "only 480 companies covered (need 500)"
    ]


def test_exact_thresholds_still_publish():
    report = dict(GOOD, covered=500, verdict_rate=0.98, all_five_rate_non_financial=0.85)
    assert build.publish_problems(report, min_fresh_rate=0.8, min_covered=500) == []


def test_full_builds_require_500_companies_but_small_samples_do_not(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(build, "build", lambda *args, **kwargs: dict(GOOD, universe=25, covered=25, fresh=25))
    monkeypatch.setattr(build, "publish_problems", lambda report, rate, min_covered: seen.append(min_covered) or [])
    monkeypatch.setattr(sys, "argv", ["lens.build", "--out", str(tmp_path), "--tickers", "AAPL"])
    assert build.main() == 0
    monkeypatch.setattr(build, "load_universe", lambda: ["AAPL"])
    monkeypatch.setattr(sys, "argv", ["lens.build", "--out", str(tmp_path)])
    assert build.main() == 0
    assert seen == [0, build.MIN_COVERED]


def test_a_failed_build_can_never_reach_the_publish_job():
    workflow = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "nightly-snapshots.yml")
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    assert jobs["publish"]["needs"] == "build"
    bypasses = ("always()", "failure()", "cancelled()", "success() ||")
    conditions = [jobs["publish"].get("if", "")] + [step.get("if", "") for step in jobs["build"]["steps"]]
    assert not any(b in str(c) for b in bypasses for c in conditions)
    assert "continue-on-error" not in jobs["build"]
    assert all("continue-on-error" not in step for step in jobs["build"]["steps"])


def test_main_fails_with_a_readable_reason_and_keeps_yesterday(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(build, "build", lambda *args, **kwargs: dict(NO_EPS_NIGHT))
    monkeypatch.setattr(sys, "argv", ["lens.build", "--out", str(tmp_path), "--tickers", "AAPL"])
    assert build.main() == 1
    err = capsys.readouterr().err
    assert "::error::Kept yesterday's data: only 0% of non-financial companies got all five investors" in err
