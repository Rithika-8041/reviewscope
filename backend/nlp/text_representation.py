"""
Text representation: turn cleaned reviews into numbers.

Machine learning models need fixed-length numeric vectors, not text. Each
review becomes one row of a DOCUMENT-TERM MATRIX (DTM): one row per review, one
column per vocabulary word. Two ways to fill the cells:

Bag of Words (BoW) - scikit-learn's CountVectorizer
    cell = how many times the word occurs in the review.
    Simple, but frequent words dominate whether or not they are informative,
    and word order is lost ("not good, bad" == "bad, not good").

TF-IDF - scikit-learn's TfidfVectorizer
    cell = tf(t, d) * idf(t),   idf(t) = ln((1 + n) / (1 + df(t))) + 1
    then each row is scaled to length 1 (L2 norm).
    A word in every review (high df) gets a low idf, so it fades; a word that
    appears often in *this* review but rarely elsewhere stands out.
    TF-IDF is ReviewScope's primary representation (sentiment model and LSA).

Data leakage note
-----------------
The vectorizers here are fitted on the scraped reviews themselves. That is
fine for exploration and for topic modelling, which are unsupervised (there
are no labels to leak). The sentiment classifier (Phase 5) uses its OWN
vectorizer fitted only on its training split, and only `transform`s scraped
reviews, so its test score is honest.

Input: the token lists produced by preprocessing (kept reviews only). They are
already lowercased, filtered and lemmatized, so the vectorizers are told to
split on spaces and change nothing else.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from nlp.language_model import top_ngrams, unigram_bigram_counts

TOP_TERMS = 40
SAMPLE_ROWS = 8
SAMPLE_COLS = 10


def _identity_vectorizer_kwargs() -> dict:
    # Text is pre-tokenized (joined with spaces): split on whitespace only.
    return {"tokenizer": str.split, "preprocessor": None, "lowercase": False, "token_pattern": None}


def build_representation(rows: list[dict]) -> dict:
    """
    `rows` are preprocessing rows with status "kept" (fields: id, cleaned, tokens, original).
    Returns everything the Text Mining page shows, plus fitted objects under
    "_fitted" (kept in memory for topic modelling; never sent to the browser).
    """
    docs = [r["cleaned"] for r in rows]
    ids = [r["id"] for r in rows]
    n_docs = len(docs)

    # --- Bag of Words -------------------------------------------------------------
    count_vec = CountVectorizer(**_identity_vectorizer_kwargs())
    X_counts = count_vec.fit_transform(docs)            # sparse (n_docs x vocab)
    vocab = count_vec.get_feature_names_out()
    term_counts = np.asarray(X_counts.sum(axis=0)).ravel()
    doc_freq = np.asarray((X_counts > 0).sum(axis=0)).ravel()

    # --- TF-IDF -------------------------------------------------------------------------
    tfidf_vec = TfidfVectorizer(**_identity_vectorizer_kwargs(), vocabulary=count_vec.vocabulary_)
    X_tfidf = tfidf_vec.fit_transform(docs)
    idf = tfidf_vec.idf_
    mean_tfidf = np.asarray(X_tfidf.mean(axis=0)).ravel()

    n_cells = X_counts.shape[0] * X_counts.shape[1]
    sparsity = 1 - X_counts.nnz / n_cells if n_cells else 0.0

    by_count = np.argsort(-term_counts, kind="stable")[:TOP_TERMS]
    by_tfidf = np.argsort(-mean_tfidf, kind="stable")[:TOP_TERMS]
    top_count_terms = [
        {"term": vocab[i], "count": int(term_counts[i]), "doc_freq": int(doc_freq[i]), "idf": round(float(idf[i]), 4)}
        for i in by_count
    ]
    top_tfidf_terms = [
        {
            "term": vocab[i],
            "mean_tfidf": round(float(mean_tfidf[i]), 5),
            "count": int(term_counts[i]),
            "doc_freq": int(doc_freq[i]),
            "idf": round(float(idf[i]), 4),
        }
        for i in by_tfidf
    ]

    # --- A readable slice of the matrix ---------------------------------------------
    # Columns: the most widespread terms. Rows: reviews with the most non-zero
    # cells in those columns, so the slice isn't all zeros (labelled as such in the UI).
    cols = np.argsort(-doc_freq, kind="stable")[:SAMPLE_COLS]
    if n_docs:
        nonzero_in_cols = np.asarray((X_counts[:, cols] > 0).sum(axis=1)).ravel()
        sample_rows = np.argsort(-nonzero_in_cols, kind="stable")[:SAMPLE_ROWS]
        sample_rows = np.sort(sample_rows)
    else:
        sample_rows = np.array([], dtype=int)
    counts_dense = X_counts[sample_rows][:, cols].toarray() if len(sample_rows) else np.zeros((0, len(cols)))
    tfidf_dense = X_tfidf[sample_rows][:, cols].toarray() if len(sample_rows) else np.zeros((0, len(cols)))
    sample = {
        "columns": [vocab[c] for c in cols],
        "rows": [
            {
                "id": ids[r],
                "cleaned": docs[r],
                "counts": [int(v) for v in counts_dense[k]],
                "tfidf": [round(float(v), 3) for v in tfidf_dense[k]],
            }
            for k, r in enumerate(sample_rows)
        ],
    }

    # --- N-grams and a bigram language model ----------------------------------------
    token_lists = [r["tokens"] for r in rows]
    unigrams, bigrams = unigram_bigram_counts(token_lists)

    vocabulary_table = sorted(
        (
            {"term": vocab[i], "count": int(term_counts[i]), "doc_freq": int(doc_freq[i]), "idf": round(float(idf[i]), 4)}
            for i in range(len(vocab))
        ),
        key=lambda t: (-t["count"], t["term"]),
    )

    return {
        "n_docs": n_docs,
        "vocab_size": int(len(vocab)),
        "shape": [int(X_counts.shape[0]), int(X_counts.shape[1])],
        "nonzero": int(X_counts.nnz),
        "sparsity": round(float(sparsity), 5),
        "bow_top": top_count_terms,
        "tfidf_top": top_tfidf_terms,
        "sample": sample,
        "bigrams": top_ngrams(token_lists, 2, 20),
        "trigrams": top_ngrams(token_lists, 3, 20),
        "vocabulary": vocabulary_table,
        "_fitted": {
            "ids": ids,
            "vocab": vocab,
            "X_counts": X_counts,
            "X_tfidf": X_tfidf,
            "idf": idf,
            "unigrams": unigrams,
            "bigrams": bigrams,
        },
    }


def doc_vector(fitted: dict, review_id: str, limit: int = 25) -> dict | None:
    """One review's TF-IDF vector: its non-zero terms with tf, idf and final weight."""
    try:
        row = fitted["ids"].index(review_id)
    except ValueError:
        return None
    counts = fitted["X_counts"].getrow(row)
    weights = fitted["X_tfidf"].getrow(row)
    vocab, idf = fitted["vocab"], fitted["idf"]
    w = dict(zip(weights.indices.tolist(), weights.data.tolist()))
    terms = [
        {
            "term": vocab[j],
            "tf": int(tf),
            "idf": round(float(idf[j]), 4),
            "tf_x_idf": round(float(tf * idf[j]), 4),
            "weight": round(float(w.get(j, 0.0)), 4),   # after L2 normalisation
        }
        for j, tf in zip(counts.indices.tolist(), counts.data.tolist())
    ]
    terms.sort(key=lambda t: -t["weight"])
    norm = float(np.sqrt(sum(t["tf_x_idf"] ** 2 for t in terms)))
    return {"id": review_id, "nonzero": len(terms), "l2_norm_before": round(norm, 4), "terms": terms[:limit]}
