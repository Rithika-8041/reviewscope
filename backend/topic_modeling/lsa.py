"""
LSA, Latent Semantic Analysis: topics as directions in TF-IDF space.

    X  (reviews × words, TF-IDF)  ≈  U_k · Σ_k · V_kᵀ          (truncated SVD)

* V_kᵀ (k × words): each row is a topic, a weighting of every word.
* Σ_k: singular values σ, the strength of each topic. A topic's IMPORTANCE is
  its share of σ² among the k topics (σ_t² / Σ σ_j²), which is how much of the
  matrix's "energy" the SVD assigns to it.

  We also report scikit-learn's explained_variance_ratio_, but it is NOT used as
  importance: TruncatedSVD doesn't centre the data, so the first component
  mostly captures the average review. That direction is the strongest (largest σ)
  yet varies little across reviews, so its "explained variance" can look tiny.
* U_k Σ_k (reviews × k): how strongly each review expresses each topic.

Reading LSA topics
------------------
SVD components are orthogonal axes, so word weights can be positive or
negative: a component contrasts the words at its positive end with those at
its negative end. We show the strongest positive words as the topic, and the
strongest negative words as "contrasts with".

The first component usually points towards the average review, so it often
lists the most common words overall rather than a distinct theme. This is
expected, not a bug, and is explained in the UI.

LSA is unsupervised: it finds structure in word co-occurrence. It does not
know or predict sentiment.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD

from topic_modeling.common import representative, sentiment_split

TOP_WORDS = 10
CONTRAST_WORDS = 5


def run_lsa(X_tfidf, vocab, rows: list[dict], n_topics: int, sentiment_by_id: dict[str, str]) -> dict:
    k = n_topics   # already capped by effective_topics()
    svd = TruncatedSVD(n_components=k, algorithm="randomized", n_iter=10, random_state=42)
    doc_scores = svd.fit_transform(X_tfidf)            # U_k Σ_k  (reviews × k)
    # SVD signs are arbitrary; flip each component so its strongest words are positive.
    for t in range(k):
        comp = svd.components_[t]
        if abs(comp.min()) > abs(comp.max()):
            svd.components_[t] = -comp
            doc_scores[:, t] = -doc_scores[:, t]
    dominant = np.argmax(doc_scores, axis=1)
    ids = [r["id"] for r in rows]
    energy = svd.singular_values_ ** 2
    importance = energy / energy.sum()

    topics = []
    for t in range(k):
        comp = svd.components_[t]
        top = np.argsort(-comp)[:TOP_WORDS]
        low = np.argsort(comp)[:CONTRAST_WORDS]
        topics.append(
            {
                "id": t,
                "words": [{"term": vocab[i], "weight": round(float(comp[i]), 4)} for i in top],
                "contrasts": [
                    {"term": vocab[i], "weight": round(float(comp[i]), 4)} for i in low if comp[i] < 0
                ],
                "importance": round(float(importance[t]), 5),
                "explained_variance": round(float(svd.explained_variance_ratio_[t]), 5),
                "singular_value": round(float(svd.singular_values_[t]), 4),
                "dominant_reviews": int((dominant == t).sum()),
                "sentiment": sentiment_split(dominant, t, ids, sentiment_by_id),
                "examples": representative(doc_scores, t, rows),
            }
        )
    return {
        "n_topics": k,
        "total_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 5),
        "topics": topics,
        "_dominant": dominant.tolist(),
    }
