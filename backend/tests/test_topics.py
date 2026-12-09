"""
Topic modelling tests on a corpus with four planted themes. A correct LSA or
LDA must recover them: each found topic should be dominated by one theme.
"""

import math
import random

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer

from topic_modeling import TopicError, TopicOptions, run_topic_models
from topic_modeling.common import effective_topics
from topic_modeling.lda import umass_coherence

THEMES = {
    "performance": "crash fps stutter optimization lag performance bug patch".split(),
    "price": "price money worth value sale refund expensive cheap".split(),
    "story": "story character ending plot writing dialogue quest lore".split(),
    "coop": "friend coop multiplayer server matchmaking online team play".split(),
}


def planted_corpus(n=200, seed=1):
    rnd = random.Random(seed)
    rows, truth = [], []
    noise = sum(THEMES.values(), [])
    for i in range(n):
        theme = rnd.choice(list(THEMES))
        words = rnd.choices(THEMES[theme], k=8) + rnd.choices(noise, k=2) + ["game"]
        rows.append({"id": f"r{i}", "cleaned": " ".join(words), "original": " ".join(words)})
        truth.append(theme)
    return rows, truth


def theme_of(words):
    """Which planted theme a topic's top words belong to (majority vote)."""
    votes = {t: sum(w in vocab for w in words) for t, vocab in THEMES.items()}
    return max(votes, key=votes.get), max(votes.values())


@pytest.fixture(scope="module")
def result():
    rows, _ = planted_corpus()
    sentiment = {r["id"]: ("positive" if i % 2 else "negative") for i, r in enumerate(rows)}
    return run_topic_models(rows, TopicOptions(n_topics=4), sentiment)


@pytest.mark.parametrize("method", ["lsa", "lda"])
def test_recovers_the_planted_themes(result, method):
    found = [theme_of([w["term"] for w in t["words"][:6]]) for t in result[method]["topics"]]
    assert sorted(theme for theme, _ in found) == sorted(THEMES)      # one topic per theme
    assert all(hits >= 5 for _, hits in found)                          # 5+ of top 6 words on-theme


def test_very_common_word_is_filtered(result):
    # "game" is in every review (> max_df = 90%), so it can't blur the topics
    assert all(w["term"] != "game" for m in ("lsa", "lda") for t in result[m]["topics"] for w in t["words"])
    assert result["filters"] == {"min_df": 2, "max_df": 0.9}


def test_lda_distributions_are_consistent(result):
    lda = result["lda"]
    assert sum(t["prevalence"] for t in lda["topics"]) == pytest.approx(1, abs=1e-3)
    assert sum(t["dominant_reviews"] for t in lda["topics"]) == result["n_docs"]
    for t in lda["topics"]:
        probs = [w["weight"] for w in t["words"]]
        assert probs == sorted(probs, reverse=True) and all(0 < p < 1 for p in probs)
        assert t["coherence"] < 0
        assert t["sentiment"]["positive"] + t["sentiment"]["negative"] == t["dominant_reviews"]
    assert lda["restarts"]["count"] == 3 and lda["perplexity"] == min(lda["restarts"]["perplexities"])
    assert lda["doc_topic_prior"] == 0.05


def test_lsa_components_read_positive_and_variance_is_ordered(result):
    lsa = result["lsa"]
    for t in lsa["topics"]:
        assert t["words"][0]["weight"] > 0                 # sign flipped so top words are positive
        assert all(c["weight"] < 0 for c in t["contrasts"])
    assert 0 < lsa["total_explained_variance"] <= 1
    importance = [t["importance"] for t in lsa["topics"]]
    assert sum(importance) == pytest.approx(1, abs=1e-3) and importance == sorted(importance, reverse=True)
    assert len(lsa["topics"][0]["examples"]) == 3


def test_umass_coherence_matches_hand_calculation():
    docs = ["a b", "a b", "a c", "b"]
    cv = CountVectorizer(token_pattern=r"\S+")
    X = cv.fit_transform(docs)
    idx = [cv.vocabulary_[w] for w in ("a", "b", "c")]
    # D(a)=3, D(b)=3; pairs (a,b): log((2+1)/3), (a,c): log((1+1)/3), (b,c): log((0+1)/3)
    expected = math.log(3 / 3) + math.log(2 / 3) + math.log(1 / 3)
    assert umass_coherence(X, idx) == pytest.approx(expected)


def test_ignore_words_are_removed():
    rows, _ = planted_corpus()
    out = run_topic_models(rows, TopicOptions(n_topics=4, ignore_words=("crash", "price")))
    words = {w["term"] for m in ("lsa", "lda") for t in out[m]["topics"] for w in t["words"]}
    assert not words & {"crash", "price"}
    assert out["options"]["ignore_words"] == ["crash", "price"]


def test_k_is_capped_by_the_data():
    assert effective_topics(5, n_docs=14, n_words=5) == 4
    assert effective_topics(10, n_docs=200, n_words=500) == 10
    assert effective_topics(5, n_docs=3, n_words=3) == 2


def test_too_few_reviews_raises():
    rows, _ = planted_corpus(n=8)
    with pytest.raises(TopicError) as exc:
        run_topic_models(rows, TopicOptions())
    assert exc.value.code == "too_few_reviews"


def test_results_are_reproducible():
    rows, _ = planted_corpus(n=80, seed=3)
    a = run_topic_models(rows, TopicOptions(n_topics=3))
    b = run_topic_models(rows, TopicOptions(n_topics=3))
    assert a["lda"]["topics"] == b["lda"]["topics"] and a["lsa"]["topics"] == b["lsa"]["topics"]
