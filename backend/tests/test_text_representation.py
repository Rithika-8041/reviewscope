"""
Text representation tests. The tiny corpus is the same three documents used in
the Text Mining page's worked example, so the page's numbers are checked here.
"""

import math

import pytest

from nlp.language_model import next_word_distribution, top_ngrams, unigram_bigram_counts
from nlp.text_representation import build_representation, doc_vector


def rows(texts):
    return [{"id": f"d{i}", "cleaned": t, "tokens": t.split(), "original": t} for i, t in enumerate(texts)]


DOCS = ["great story great combat", "combat feels slow", "story is great"]


@pytest.fixture
def rep():
    return build_representation(rows(DOCS))


def test_shape_vocabulary_and_sparsity(rep):
    assert rep["shape"] == [3, 6] and rep["vocab_size"] == 6
    assert rep["nonzero"] == 9                                   # 3 + 3 + 3 distinct words
    assert rep["sparsity"] == pytest.approx(1 - 9 / 18)


def test_bag_of_words_counts(rep):
    top = {t["term"]: t for t in rep["bow_top"]}
    assert top["great"]["count"] == 3 and top["great"]["doc_freq"] == 2
    assert top["feels"]["count"] == 1 and top["feels"]["doc_freq"] == 1


def test_idf_matches_smoothed_formula(rep):
    top = {t["term"]: t for t in rep["bow_top"]}
    n = 3
    assert top["feels"]["idf"] == pytest.approx(math.log((1 + n) / (1 + 1)) + 1, abs=1e-4)   # 1.6931
    assert top["combat"]["idf"] == pytest.approx(math.log((1 + n) / (1 + 2)) + 1, abs=1e-4)  # 1.2877


def test_tfidf_values_match_the_worked_example(rep):
    vec = {t["term"]: t["weight"] for t in doc_vector(rep["_fitted"], "d0")["terms"]}
    assert vec == pytest.approx({"great": 0.816, "story": 0.408, "combat": 0.408}, abs=1e-3)
    vec2 = {t["term"]: t["weight"] for t in doc_vector(rep["_fitted"], "d1")["terms"]}
    assert vec2 == pytest.approx({"combat": 0.474, "feels": 0.623, "slow": 0.623}, abs=1e-3)


def test_doc_vector_is_l2_normalised_and_sorted(rep):
    v = doc_vector(rep["_fitted"], "d2")
    weights = [t["weight"] for t in v["terms"]]
    assert weights == sorted(weights, reverse=True)
    assert sum(w * w for w in weights) == pytest.approx(1.0, abs=1e-3)   # weights are rounded to 4 dp
    assert doc_vector(rep["_fitted"], "nope") is None


def test_matrix_sample_lines_up_with_columns(rep):
    sample = rep["sample"]
    assert len(sample["columns"]) == 6
    for row in sample["rows"]:
        assert len(row["counts"]) == len(row["tfidf"]) == 6
        for term, c, w in zip(sample["columns"], row["counts"], row["tfidf"]):
            assert (c == 0) == (w == 0)
            assert c == row["cleaned"].split().count(term)


def test_ngrams_do_not_cross_reviews():
    token_lists = [["not", "worth", "money"], ["waste", "money"], ["not", "worth", "price"]]
    bigrams = {b["ngram"]: b["count"] for b in top_ngrams(token_lists, 2)}
    assert bigrams["not worth"] == 2 and "money waste" not in bigrams
    tri = top_ngrams(token_lists, 3)
    assert {t["ngram"] for t in tri} == {"not worth money", "not worth price"}


def test_bigram_language_model_probabilities():
    uni, bi = unigram_bigram_counts([["not", "worth"], ["not", "worth"], ["not", "fun"], ["fun", "game"]])
    dist = next_word_distribution(uni, bi, "not")
    assert dist["total"] == 3
    assert [(n["word"], n["probability"]) for n in dist["next"]] == [("worth", pytest.approx(2 / 3, abs=1e-4)), ("fun", pytest.approx(1 / 3, abs=1e-4))]
    assert next_word_distribution(uni, bi, "unseen")["next"] == []


def test_empty_corpus_does_not_crash():
    with pytest.raises(ValueError):
        build_representation([])        # sklearn: empty vocabulary; preprocessing never passes this
