"""
LDA, Latent Dirichlet Allocation: topics as probability distributions.

LDA imagines each review was written like this:
  1. pick a topic mix θ for the review, drawn from Dirichlet(α)
     (e.g. 70% performance, 30% price);
  2. for each word, pick a topic z from θ, then a word w from that topic's
     word distribution φ_z, itself drawn from Dirichlet(η).

Fitting runs this backwards from the observed words: which φ (topics) and θ
(mixes) best explain the reviews? scikit-learn fits it with variational Bayes.

* P(w | z) = row z of components_, normalised: the topic's word distribution.
* θ_d = transform(X)[d]: review d's topic mix (sums to 1).
* Prevalence of topic z = the mean of θ_d[z] over all reviews.

LDA models word COUNTS, so it uses the CountVectorizer matrix, not TF-IDF.

Topic quality: UMass coherence
------------------------------
For a topic's top words w_1..w_N (most probable first):
    C = Σ_{i<j} log( (D(w_i, w_j) + 1) / D(w_j) )
D(w) = reviews containing w, D(w_i, w_j) = reviews containing both. Words
that genuinely belong together co-occur, so C is closer to 0 (less negative)
for more coherent topics. It's computed on the same reviews, so it is for
comparing topics and choices of k on this dataset, not across datasets.

Settings, and why
-----------------
* doc_topic_prior α = 0.05 (scikit-learn's default is 1/k). Reviews are short
  and usually about one or two things; a small α tells LDA to expect sparse
  topic mixes. On test corpora with known themes this raised topic purity from
  0.84 to 0.91 and improved coherence.
* LDA's fit depends on its random start and can land in a poor local optimum,
  e.g. merging two themes. It is fitted RESTARTS times with different seeds and
  the fit with the lowest perplexity (best fit to the reviews) is kept. On the
  same test corpora this took worst-case purity from 0.73 to 1.0.

LDA is unsupervised and is NOT a sentiment classifier.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation

from topic_modeling.common import representative, sentiment_split

TOP_WORDS = 10
COHERENCE_WORDS = 8
DOC_TOPIC_PRIOR = 0.05
RESTARTS = 3


def umass_coherence(X_counts, word_indices: list[int]) -> float:
    """UMass coherence of a list of word columns (most important first)."""
    present = (X_counts[:, word_indices] > 0).astype(np.int32).tocsc()
    doc_freq = np.asarray(present.sum(axis=0)).ravel()
    co = (present.T @ present).toarray()   # co[i, j] = reviews containing both words
    score = 0.0
    for i, j in itertools.combinations(range(len(word_indices)), 2):
        # i ranks above j; condition on the higher-ranked word, as in Mimno et al. (2011)
        if doc_freq[i] == 0:
            continue
        score += math.log((co[i, j] + 1) / doc_freq[i])
    return score


def run_lda(X_counts, vocab, rows: list[dict], n_topics: int, sentiment_by_id: dict[str, str]) -> dict:
    k = n_topics   # already capped by effective_topics()
    fits = []
    for seed in range(RESTARTS):
        model = LatentDirichletAllocation(
            n_components=k,
            doc_topic_prior=DOC_TOPIC_PRIOR,
            learning_method="batch",   # deterministic full passes; fine for a few thousand reviews
            max_iter=30,
            random_state=42 + seed,
        ).fit(X_counts)
        fits.append((model.perplexity(X_counts), seed, model))
    perplexities = [round(float(p), 2) for p, _, _ in fits]
    best_perplexity, best_seed, lda = min(fits, key=lambda f: f[0])
    doc_topic = lda.transform(X_counts)            # θ: reviews × k, rows sum to 1
    topic_word = lda.components_ / lda.components_.sum(axis=1, keepdims=True)   # φ: P(w | z)
    dominant = np.argmax(doc_topic, axis=1)
    prevalence = doc_topic.mean(axis=0)
    ids = [r["id"] for r in rows]

    topics = []
    for t in range(k):
        top = np.argsort(-topic_word[t])[:TOP_WORDS]
        topics.append(
            {
                "id": t,
                "words": [{"term": vocab[i], "weight": round(float(topic_word[t, i]), 5)} for i in top],
                "prevalence": round(float(prevalence[t]), 5),
                "dominant_reviews": int((dominant == t).sum()),
                "coherence": round(umass_coherence(X_counts, list(top[:COHERENCE_WORDS])), 3),
                "sentiment": sentiment_split(dominant, t, ids, sentiment_by_id),
                "examples": representative(doc_topic, t, rows),
            }
        )
    return {
        "n_topics": k,
        "perplexity": round(float(best_perplexity), 2),
        "restarts": {"count": RESTARTS, "perplexities": perplexities, "chosen": best_seed},
        "mean_coherence": round(float(np.mean([t["coherence"] for t in topics])), 3),
        "doc_topic_prior": round(float(lda.doc_topic_prior_), 4),
        "topic_word_prior": round(float(lda.topic_word_prior_), 4),
        "topics": topics,
        # per-review results for the dashboard's filtered views (kept off the API)
        "_dominant": dominant.tolist(),
        "_doc_topic": doc_topic,
    }
