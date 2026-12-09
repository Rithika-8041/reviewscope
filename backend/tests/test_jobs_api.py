"""
Job lifecycle tests through the HTTP API, with the scraper replaced by a fake
so no network is used. The fake reports progress like the real scrapers do.
"""

import threading
import time

import pytest
from fastapi.testclient import TestClient

import jobs
from main import app
from scraper.errors import ScrapeError
from scraper.models import Review

client = TestClient(app)


def fake_reviews(n):
    return [
        Review(
            id=f"steam-{i}",
            text=f"Synthetic review {i} {'great fun' if i % 2 else 'too many bugs'} " + ("variant " * (i % 7)),
            source="steam",
            date=f"2025-01-{(i % 28) + 1:02d}T00:00:00+00:00",
            helpful_votes=i,
            source_label="positive" if i % 2 else "negative",
        )
        for i in range(n)
    ]


def wait_for(job_id, statuses=("completed", "failed"), timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in statuses:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job did not finish: {body}")


@pytest.fixture
def fake_steam(monkeypatch):
    calls = {}

    def scrape(app_id, max_reviews, *, language, progress, should_stop, **_):
        calls.update(app_id=app_id, max_reviews=max_reviews, language=language)
        progress(50, 1, "Fetched page 1")
        return fake_reviews(min(max_reviews, 60)), {"pages": 1, "total_reviews": 60, "duplicates_removed": 0}

    monkeypatch.setattr(jobs, "scrape_steam", scrape)
    return calls


STEAM_URL = "https://store.steampowered.com/app/1245620/ELDEN_RING/"


def test_job_runs_to_completion(fake_steam):
    res = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100})
    assert res.status_code == 202
    job = res.json()
    assert job["source"] == "steam" and job["status"] in ("queued", "running", "completed")

    done = wait_for(job["id"])
    assert done["status"] == "completed"
    assert [(st["name"], st["status"]) for st in done["stages"]] == [
        ("scraping", "completed"),
        ("preprocessing", "completed"),
        ("representation", "completed"),
        ("sentiment", "completed"),
        ("topics", "completed"),
    ]
    assert done["collected"] == 60
    assert done["summary"]["total_reviews"] == 60
    assert any("Collected 60 reviews" in e["message"] for e in done["log"])
    assert fake_steam == {"app_id": 1245620, "max_reviews": 100, "language": "english"}


def test_max_reviews_is_capped_by_server(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 10_000_000}).json()
    wait_for(job["id"])
    assert job["target"] == 2000 and fake_steam["max_reviews"] == 2000


def test_reviews_endpoint_paginates_filters_and_sorts(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])

    page = client.get(f"/api/jobs/{job['id']}/reviews", params={"limit": 10, "offset": 10}).json()
    assert page["total"] == 60 and page["collected"] == 60 and len(page["items"]) == 10

    bugs = client.get(f"/api/jobs/{job['id']}/reviews", params={"q": "BUGS", "limit": 200}).json()
    assert bugs["total"] == 30 and all("bugs" in r["text"] for r in bugs["items"])

    pos = client.get(f"/api/jobs/{job['id']}/reviews", params={"label": "positive", "limit": 200}).json()
    assert pos["total"] == 30

    helpful = client.get(f"/api/jobs/{job['id']}/reviews", params={"sort": "helpful", "limit": 3}).json()
    assert [r["helpful_votes"] for r in helpful["items"]] == [59, 58, 57]

    oldest = client.get(f"/api/jobs/{job['id']}/reviews", params={"sort": "oldest", "limit": 1}).json()
    assert oldest["items"][0]["date"].startswith("2025-01-01")


def test_scrape_error_becomes_failed_job(monkeypatch):
    def boom(*a, **k):
        raise ScrapeError("rate_limited", "Steam is rate-limiting requests.")

    monkeypatch.setattr(jobs, "scrape_steam", boom)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    done = wait_for(job["id"])
    assert done["status"] == "failed"
    assert done["error"] == {"code": "rate_limited", "message": "Steam is rate-limiting requests.", "stage": "scraping"}
    assert done["stages"][1]["status"] == "pending"     # later stages never ran


def test_unexpected_exception_does_not_leave_job_running(monkeypatch):
    monkeypatch.setattr(jobs, "scrape_steam", lambda *a, **k: 1 / 0)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    done = wait_for(job["id"])
    assert done["status"] == "failed" and done["error"]["code"] == "internal_error"


def test_cancel_stops_collecting_but_still_analyses(monkeypatch):
    started = threading.Event()

    def slow(app_id, max_reviews, *, language, progress, should_stop, **_):
        started.set()
        collected = []
        while not should_stop():
            time.sleep(0.01)
        collected = fake_reviews(5)
        return collected, {"pages": 1, "stopped_early": True}

    monkeypatch.setattr(jobs, "scrape_steam", slow)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    assert started.wait(2)
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    done = wait_for(job["id"])
    assert done["status"] == "completed" and done["collected"] == 5
    assert done["stages"][0]["status"] == "stopped" and done["stages"][1]["status"] == "completed"
    # 5 reviews are too few for topic modelling: skipped with a reason, job still completes
    assert done["stages"][4]["status"] == "skipped" and "at least 10" in done["stages"][4]["note"]
    res = client.get(f"/api/jobs/{job['id']}/topics")
    assert res.status_code == 409 and res.json()["detail"]["code"] == "skipped"


def test_invalid_url_is_rejected_before_any_job():
    res = client.post("/api/jobs", json={"url": "http://169.254.169.254/"})
    assert res.status_code == 422
    assert res.json()["detail"]["code"] == "private_address"


def test_unknown_job_is_404():
    res = client.get("/api/jobs/doesnotexist")
    assert res.status_code == 404 and res.json()["detail"]["code"] == "job_not_found"
    assert client.get("/api/jobs/doesnotexist/reviews").status_code == 404


def test_too_many_concurrent_jobs_returns_429(monkeypatch):
    release = threading.Event()

    def blocking(*a, **k):
        release.wait(5)
        return fake_reviews(1), {}

    monkeypatch.setattr(jobs, "scrape_steam", blocking)
    ids = [client.post("/api/jobs", json={"url": STEAM_URL}).json()["id"] for _ in range(3)]
    res = client.post("/api/jobs", json={"url": STEAM_URL})
    assert res.status_code == 429 and res.json()["detail"]["code"] == "busy"
    release.set()
    for i in ids:
        wait_for(i)


# --- Phase 3: preprocessing through the API ------------------------------------------

def test_preprocessing_endpoints(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])

    summary = client.get(f"/api/jobs/{job['id']}/preprocessing").json()
    stats = summary["stats"]
    # 60 reviews but only 2 base texts x 7 "variant" counts = 14 distinct cleaned texts
    assert stats["total_reviews"] == 60 and stats["kept"] == 14 and stats["removed_duplicate"] == 46
    assert summary["options"] == {"remove_stopwords": True, "keep_negations": True, "lemmatize": True}
    assert len(summary["steps"]) == 5

    kept = client.get(f"/api/jobs/{job['id']}/preprocessing/rows", params={"status": "kept", "limit": 200}).json()
    assert kept["total"] == 14
    row = kept["items"][0]
    assert row["original"].startswith("Synthetic review 0") and row["cleaned"].startswith("synthetic review")
    removed = client.get(f"/api/jobs/{job['id']}/preprocessing/rows", params={"status": "removed", "limit": 5}).json()
    assert removed["total"] == 46 and removed["items"][0]["duplicate_of"]
    search = client.get(f"/api/jobs/{job['id']}/preprocessing/rows", params={"q": "bug", "limit": 200}).json()
    assert search["total"] == 30                           # matches cleaned "bug" (lemma of "bugs")

    trace = client.get(f"/api/jobs/{job['id']}/preprocessing/trace/steam-1").json()
    assert trace["steps"][0]["step"] == "Scraped text" and trace["steps"][-1]["step"] == "Lemmatize"
    assert client.get(f"/api/jobs/{job['id']}/preprocessing/trace/nope").status_code == 404


def test_rerun_preprocessing_with_new_options(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])
    res = client.post(f"/api/jobs/{job['id']}/preprocess", json={"remove_stopwords": False, "keep_negations": True, "lemmatize": False})
    assert res.status_code == 202
    done = wait_for(job["id"])
    assert done["status"] == "completed"
    summary = client.get(f"/api/jobs/{job['id']}/preprocessing").json()
    assert summary["options"]["lemmatize"] is False
    row = client.get(f"/api/jobs/{job['id']}/preprocessing/rows", params={"limit": 1}).json()["items"][0]
    assert "too" in row["tokens"] and "bugs" in row["tokens"]   # stopwords kept, no lemmatizing


def test_preprocessing_not_ready_and_busy_conflicts(monkeypatch):
    release = threading.Event()

    def blocking(*a, **k):
        release.wait(5)
        return fake_reviews(3), {}

    monkeypatch.setattr(jobs, "scrape_steam", blocking)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    res = client.get(f"/api/jobs/{job['id']}/preprocessing")
    assert res.status_code == 409 and res.json()["detail"]["code"] == "not_ready"
    release.set()
    time.sleep(0.05)
    # a moment later it may still be running preprocessing; either way a re-run must not overlap
    status = client.get(f"/api/jobs/{job['id']}").json()["status"]
    if status in ("queued", "running"):
        assert client.post(f"/api/jobs/{job['id']}/preprocess", json={}).status_code == 409
    wait_for(job["id"])


def test_all_empty_reviews_fail_preprocessing(monkeypatch):
    def emoji_only(*a, **k):
        return [Review(id=f"e{i}", text="👍🔥" * (i + 1), source="steam") for i in range(3)], {}

    monkeypatch.setattr(jobs, "scrape_steam", emoji_only)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    done = wait_for(job["id"])
    assert done["status"] == "failed" and done["error"]["code"] == "nothing_left" and done["error"]["stage"] == "preprocessing"


# --- Phase 4: representation through the API ------------------------------------------

def test_representation_endpoints(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])
    rep = client.get(f"/api/jobs/{job['id']}/representation").json()
    assert rep["n_docs"] == 14 and rep["shape"][0] == 14 and rep["shape"][1] == rep["vocab_size"]
    assert "_fitted" not in rep and "vocabulary" not in rep
    assert rep["bow_top"][0]["count"] >= rep["bow_top"][-1]["count"]
    assert rep["sample"]["columns"] and len(rep["sample"]["rows"][0]["counts"]) == len(rep["sample"]["columns"])

    vocab = client.get(f"/api/jobs/{job['id']}/representation/vocabulary", params={"limit": 500}).json()
    assert vocab["total"] == rep["vocab_size"]
    assert client.get(f"/api/jobs/{job['id']}/representation/vocabulary", params={"q": "bug"}).json()["items"][0]["term"] == "bug"

    doc_id = rep["sample"]["rows"][0]["id"]
    vec = client.get(f"/api/jobs/{job['id']}/representation/doc/{doc_id}").json()
    assert abs(sum(t["weight"] ** 2 for t in vec["terms"]) - 1) < 1e-3     # rows are L2-normalised

    nxt = client.get(f"/api/jobs/{job['id']}/representation/next", params={"word": "synthetic"}).json()
    assert nxt["next"][0]["word"] == "review" and nxt["next"][0]["probability"] == 1.0

    # a removed (duplicate) review is not a matrix row
    removed = client.get(f"/api/jobs/{job['id']}/preprocessing/rows", params={"status": "removed", "limit": 1}).json()["items"][0]
    assert client.get(f"/api/jobs/{job['id']}/representation/doc/{removed['id']}").status_code == 404


def test_rerun_preprocessing_rebuilds_representation(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])
    before = client.get(f"/api/jobs/{job['id']}/representation").json()["vocab_size"]
    client.post(f"/api/jobs/{job['id']}/preprocess", json={"remove_stopwords": False, "keep_negations": True, "lemmatize": True})
    done = wait_for(job["id"])
    assert done["stages"][2] == {**done["stages"][2], "name": "representation", "status": "completed"}
    after = client.get(f"/api/jobs/{job['id']}/representation").json()["vocab_size"]
    assert after > before          # stopwords kept -> bigger vocabulary


# --- Phase 5: sentiment through the API (toy model from conftest) -----------------------

def test_sentiment_endpoints(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])

    summary = client.get(f"/api/jobs/{job['id']}/sentiment").json()
    s = summary["summary"]
    assert s["n"] == 14 and s["positive"] + s["negative"] == 14
    assert "predictions" not in summary
    # Fake reviews: odd ids say "great fun" and are labelled positive by the "site";
    # even ids say "too many bugs" and are labelled negative. The model agrees on all.
    assert summary["labelled_reviews"] == 14
    assert summary["agreement"]["accuracy"] == 1.0
    assert summary["model"]["dataset"] == "toy sentences"

    page = client.get(f"/api/jobs/{job['id']}/sentiment/reviews", params={"label": "negative", "limit": 50}).json()
    assert page["total"] == s["negative"]
    item = page["items"][0]
    assert item["label"] == "negative" and "bugs" in item["original"] and item["model_text"]

    unsure = client.get(f"/api/jobs/{job['id']}/sentiment/reviews", params={"sort": "uncertain", "limit": 50}).json()["items"]
    assert [p["confidence"] for p in unsure] == sorted(p["confidence"] for p in unsure)
    assert client.get(f"/api/jobs/{job['id']}/sentiment/reviews", params={"agreement": "disagree"}).json()["total"] == 0

    exp = client.get(f"/api/jobs/{job['id']}/sentiment/explain/{item['id']}").json()
    assert exp["label"] == "negative" and exp["towards_negative"][0]["term"] == "bug"

    card = client.get("/api/model").json()
    assert card["test_metrics"]["n"] == 2


def test_rerun_sentiment_only(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    first = wait_for(job["id"])
    pre_done = first["stages"][1]["finished_at"]
    assert client.post(f"/api/jobs/{job['id']}/sentiment").status_code == 202
    done = wait_for(job["id"])
    assert done["stages"][1]["finished_at"] == pre_done            # preprocessing not re-run
    assert done["stages"][3]["status"] == "completed"


# --- Phase 6: topics through the API ------------------------------------------------------

def test_topics_endpoints_and_rerun(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])
    t = client.get(f"/api/jobs/{job['id']}/topics").json()
    assert t["options"] == {"n_topics": 5, "ignore_words": [], "max_df": 0.9}
    assert t["n_docs"] == 14
    # the 14 fake reviews leave few distinct words, so k is lowered and reported
    assert 2 <= t["n_topics_used"] <= 5 and t["n_topics_used"] == min(5, t["vocab_size"] - 1)
    assert t["lda"]["n_topics"] == t["lsa"]["n_topics"] == len(t["lda"]["topics"]) == t["n_topics_used"]
    assert abs(sum(x["prevalence"] for x in t["lda"]["topics"]) - 1) < 1e-3
    assert sum(x["dominant_reviews"] for x in t["lda"]["topics"]) == 14
    assert t["lda"]["topics"][0]["sentiment"] is not None          # joined with predictions
    assert t["lsa"]["topics"][0]["examples"][0]["excerpt"]

    res = client.post(f"/api/jobs/{job['id']}/topics", json={"n_topics": 2, "ignore_words": ["Synthetic", " review "]})
    assert res.status_code == 202
    done = wait_for(job["id"])
    assert done["stages"][3]["finished_at"] and done["stages"][4]["status"] == "completed"
    t2 = client.get(f"/api/jobs/{job['id']}/topics").json()
    assert t2["options"]["n_topics"] == 2 and t2["options"]["ignore_words"] == ["review", "synthetic"]
    words = {w["term"] for topic in t2["lda"]["topics"] for w in topic["words"]}
    assert not words & {"synthetic", "review"}

    assert client.post(f"/api/jobs/{job['id']}/topics", json={"n_topics": 11}).status_code == 422


# --- Phase 7: dashboard and exports through the API -----------------------------------------

def test_dashboard_endpoint_and_filters(fake_steam):
    job = client.post("/api/jobs", json={"url": STEAM_URL, "max_reviews": 100}).json()
    wait_for(job["id"])
    d = client.get(f"/api/jobs/{job['id']}/dashboard").json()
    t = d["totals"]
    assert t["scraped"] == 60 and t["analysed"] == 14 and t["removed_in_preprocessing"] == 46
    assert t["positive"] + t["negative"] == t["in_filter"] == 14
    assert d["date_bounds"][0] <= d["date_bounds"][1]
    assert d["time_series"]["granularity"] == "day"
    assert sum(b["positive"] + b["negative"] for b in d["time_series"]["buckets"]) == 14
    assert d["topics"]["reviews"] == 14 and d["topics_status"] == "completed"
    assert d["distinctive"]["available"]

    neg = client.get(f"/api/jobs/{job['id']}/dashboard", params={"sentiment": "negative"}).json()
    assert neg["totals"]["in_filter"] == t["negative"] and neg["totals"]["positive"] == 0
    # distinctive words still compare both sides under a sentiment filter
    assert neg["distinctive"] == d["distinctive"]

    day = d["date_bounds"][0]
    one = client.get(f"/api/jobs/{job['id']}/dashboard", params={"date_from": day, "date_to": day}).json()
    assert 0 < one["totals"]["in_filter"] < 14
    bad = client.get(f"/api/jobs/{job['id']}/dashboard", params={"date_from": "2025-02-01", "date_to": "2025-01-01"})
    assert bad.status_code == 422
    assert client.get(f"/api/jobs/{job['id']}/dashboard", params={"date_from": "nope"}).status_code == 422

    # the review table accepts the same filters, plus a topic
    preds = client.get(f"/api/jobs/{job['id']}/sentiment/reviews", params={"date_from": day, "date_to": day, "limit": 200}).json()
    assert preds["total"] == one["totals"]["in_filter"]
    topic0 = client.get(f"/api/jobs/{job['id']}/sentiment/reviews", params={"lda_topic": 0, "limit": 200}).json()
    assert topic0["total"] == d["topics"]["lda"][0]["dominant_reviews"]
    assert all(p["lda_topic"] == 0 for p in topic0["items"])


def test_exports(fake_steam, monkeypatch):
    def scrape(app_id, max_reviews, **_):
        reviews = fake_reviews(20)
        reviews[0].text = '=HYPERLINK("http://evil.example","click me") great fun'
        return reviews, {"pages": 1}

    monkeypatch.setattr(jobs, "scrape_steam", scrape)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    wait_for(job["id"])
    for kind, name in [("raw", "reviews-raw.csv"), ("cleaned", "reviews-cleaned.csv"), ("sentiment", "sentiment-predictions.csv"), ("topics", "topics.csv")]:
        res = client.get(f"/api/jobs/{job['id']}/export/{kind}")
        assert res.status_code == 200, kind
        assert res.headers["content-type"].startswith("text/csv")
        assert res.headers["content-disposition"] == f'attachment; filename="reviewscope-{job["id"]}-{name}"'
        assert res.content.startswith(b"\xef\xbb\xbf")
    raw = client.get(f"/api/jobs/{job['id']}/export/raw").content.decode("utf-8-sig")
    assert "'=HYPERLINK" in raw and ',=HYPERLINK' not in raw

    report = client.get(f"/api/jobs/{job['id']}/export/report")
    assert report.headers["content-type"].startswith("text/markdown")
    text = report.text
    assert "# ReviewScope analysis report" in text and "Model test performance" in text
    assert "Agreement with reviewers' own verdicts" in text and "## 5. Topic modelling" in text
    assert client.get(f"/api/jobs/{job['id']}/export/other").status_code == 422


def test_exports_wait_for_their_stage(monkeypatch):
    release = threading.Event()

    def blocking(*a, **k):
        release.wait(5)
        return fake_reviews(3), {}

    monkeypatch.setattr(jobs, "scrape_steam", blocking)
    job = client.post("/api/jobs", json={"url": STEAM_URL}).json()
    assert client.get(f"/api/jobs/{job['id']}/export/sentiment").status_code == 409
    assert client.get(f"/api/jobs/{job['id']}/dashboard").status_code == 409
    release.set()
    wait_for(job["id"])
