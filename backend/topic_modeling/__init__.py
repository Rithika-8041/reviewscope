"""
Topic modelling (unsupervised): LSA (truncated SVD on TF-IDF) and LDA (a
probabilistic model on word counts). Neither predicts sentiment.
"""

from topic_modeling.common import TopicError, TopicOptions, build_matrices, effective_topics
from topic_modeling.lda import run_lda
from topic_modeling.lsa import run_lsa


def run_topic_models(rows: list[dict], opts: TopicOptions, sentiment_by_id: dict[str, str] | None = None) -> dict:
    """`rows`: kept preprocessing rows (id, cleaned, original)."""
    docs = [r["cleaned"] for r in rows]
    X_counts, X_tfidf, vocab, filters = build_matrices(docs, opts)
    sentiment_by_id = sentiment_by_id or {}
    k = effective_topics(opts.n_topics, len(docs), len(vocab))
    lsa = run_lsa(X_tfidf, vocab, rows, k, sentiment_by_id)
    lda = run_lda(X_counts, vocab, rows, k, sentiment_by_id)
    return {
        "options": opts.to_dict(),
        "n_docs": len(docs),
        "vocab_size": int(len(vocab)),
        "filters": filters,
        # Fewer topics than requested when the data can't support that many.
        "n_topics_used": k,
        "lsa": lsa,
        "lda": lda,
        # Per-review topic assignments, in the same order as `rows`. Used by the
        # dashboard and exports; never serialised to the browser.
        "_docs": {
            "ids": [r["id"] for r in rows],
            "lda_dominant": lda.pop("_dominant"),
            "lda_doc_topic": lda.pop("_doc_topic"),
            "lsa_dominant": lsa.pop("_dominant"),
        },
    }


__all__ = ["TopicError", "TopicOptions", "run_topic_models"]
