"""Dashboard analytics and export tests (pure functions; no job store)."""

import csv
import io
from datetime import date

import pandas as pd
import pytest

from analytics.dashboard import apply_filters, distinctive_words, time_series
from analytics.export import safe_cell, to_csv_bytes


def row(i, label, tokens, d=None):
    return {"id": f"r{i}", "label": label, "tokens": tokens, "date": d}


def test_distinctive_words_separate_the_two_sides():
    rows = (
        [row(i, "positive", ["game", "great", "fun"]) for i in range(30)]
        + [row(100 + i, "negative", ["game", "crash", "bug"]) for i in range(30)]
        + [row(200, "positive", ["rare"])]     # below MIN_COUNT: ignored
    )
    d = distinctive_words(rows)
    assert d["available"]
    assert {w["term"] for w in d["positive"][:2]} == {"great", "fun"}
    assert {w["term"] for w in d["negative"][:2]} == {"crash", "bug"}
    every = {w["term"] for w in d["positive"] + d["negative"]}
    assert "rare" not in every
    game = [w for w in d["positive"] + d["negative"] if w["term"] == "game"]
    assert not game or abs(game[0]["z"]) < 1          # equally common on both sides: not distinctive


def test_more_evidence_means_a_larger_z():
    rows = (
        [row(i, "positive", ["often"]) for i in range(40)]
        + [row(50 + i, "positive", ["seldom"]) for i in range(4)]
        + [row(100 + i, "negative", ["other"]) for i in range(40)]
    )
    z = {w["term"]: w["z"] for w in distinctive_words(rows)["positive"]}
    assert z["often"] > z["seldom"] > 0


def test_distinctive_words_need_both_sides():
    assert distinctive_words([row(1, "positive", ["a", "b", "c"])])["available"] is False


@pytest.mark.parametrize(
    "dates, gran, n_buckets",
    [
        (["2025-01-01", "2025-01-03"], "day", 3),            # includes the empty 2 Jan bucket
        (["2025-01-01", "2025-06-30"], "week", 27),
        (["2023-01-15", "2025-03-02"], "month", 27),
    ],
)
def test_time_series_granularity_and_gaps(dates, gran, n_buckets):
    rows = [row(i, "positive" if i % 2 else "negative", ["x"], d + "T12:00:00+00:00") for i, d in enumerate(dates)]
    ts = time_series(rows)
    assert ts["granularity"] == gran and len(ts["buckets"]) == n_buckets
    assert sum(b["positive"] + b["negative"] for b in ts["buckets"]) == len(dates)
    if gran == "week":
        assert date.fromisoformat(ts["buckets"][0]["start"]).weekday() == 0   # Monday


def test_time_series_without_dates():
    ts = time_series([row(1, "positive", ["x"])])
    assert ts == {"granularity": None, "buckets": [], "undated": 1}


def test_date_filter_is_inclusive_and_drops_undated():
    rows = [
        row(1, "positive", [], "2025-01-01T00:00:00+00:00"),
        row(2, "negative", [], "2025-01-31T23:59:00+00:00"),
        row(3, "negative", [], "2025-02-01T00:00:00+00:00"),
        row(4, "positive", [], None),
    ]
    got = apply_filters(rows, None, date(2025, 1, 1), date(2025, 1, 31))
    assert [r["id"] for r in got] == ["r1", "r2"]
    assert [r["id"] for r in apply_filters(rows, "negative", None, None)] == ["r2", "r3"]


@pytest.mark.parametrize("value", ["=HYPERLINK(\"http://x\",\"click\")", "+1+1", "-2+3", "@SUM(A1)", "\tcmd", "\rcmd"])
def test_formula_like_cells_are_neutralised(value):
    assert safe_cell(value) == "'" + value


def test_ordinary_cells_are_untouched():
    assert safe_cell("Great game") == "Great game" and safe_cell(42) == 42 and safe_cell(None) is None


def test_csv_has_bom_and_round_trips_unicode():
    data = to_csv_bytes(pd.DataFrame([{"text": "café ★ 良い", "formula": "=1+1"}]))
    assert data.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert rows == [{"text": "café ★ 良い", "formula": "'=1+1"}]
