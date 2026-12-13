"""Annual EPS history, including when Yahoo leaves the EPS rows out.

Yahoo dropped the Diluted/Basic EPS rows on most nights from Dec 2 2026 while
still reporting net income and the share count, which blanked Peter Lynch.
"""

import pandas as pd

from lens.data import annual_eps

YEARS = pd.to_datetime(["2026-09-30", "2025-09-30", "2024-09-30", "2023-09-30"])


def frame(rows):
    return pd.DataFrame({name: values for name, values in rows.items()}, index=YEARS).T


# Apple's real Yahoo figures on Dec 2 2026: no EPS rows.
INCOME_WITHOUT_EPS = frame({"Net Income Common Stockholders": [132.175e9, 112.010e9, 93.736e9, 96.995e9]})
BALANCE = frame({"Ordinary Shares Number": [14.525e9, 14.773e9, 15.117e9, 15.550e9]})


def test_reported_eps_is_used_when_yahoo_has_it():
    income = frame({"Diluted EPS": [8.98, 7.46, 6.08, 6.13], "Net Income Common Stockholders": [1, 1, 1, 1]})
    assert annual_eps(income, BALANCE) == ([8.98, 7.46, 6.08, 6.13], False)


def test_eps_is_estimated_from_net_income_and_shares_when_yahoo_omits_it():
    points, estimated = annual_eps(INCOME_WITHOUT_EPS, BALANCE)
    assert estimated is True
    assert [round(p, 2) for p in points] == [9.10, 7.58, 6.20, 6.24]


def test_estimate_keeps_losses_so_turnarounds_still_show():
    income = frame({"Net Income Common Stockholders": [77.67e9, 59.248e9, 30.425e9, -2.722e9]})
    balance = frame({"Ordinary Shares Number": [10.73e9, 10.6e9, 10.4e9, 10.2e9]})
    points, _ = annual_eps(income, balance)
    assert points[0] > 0 and points[-1] < 0


def test_estimate_stops_at_a_gap_instead_of_stretching_the_growth_period():
    balance = frame({"Ordinary Shares Number": [14.525e9, None, 15.117e9, 15.550e9]})
    points, estimated = annual_eps(INCOME_WITHOUT_EPS, balance)
    assert estimated is True and len(points) == 1


def test_a_single_reported_year_is_kept_when_there_is_nothing_to_estimate_from():
    income = frame({"Diluted EPS": [-1.5, None, None, None]})
    assert annual_eps(income, None) == ([-1.5], False)


def test_estimate_needs_the_newest_year_on_both_statements():
    balance = BALANCE.drop(columns=[YEARS[0]])
    assert annual_eps(INCOME_WITHOUT_EPS, balance) == ([], False)


def test_no_history_without_net_income_or_shares():
    assert annual_eps(INCOME_WITHOUT_EPS, frame({"Share Issued": [1e9] * 4})) == ([], False)
    assert annual_eps(None, BALANCE) == ([], False)
