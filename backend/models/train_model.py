"""
Train the sentiment classifier: TF-IDF features + Multinomial Naive Bayes.

    cd backend
    python -m models.train_model          # ~1-2 minutes; Render runs it at build time

Data
----
NLTK's Movie Reviews corpus (Pang & Lee, 2004): 1,000 positive and 1,000
negative film reviews, labelled by their authors' ratings. It is a standard,
properly labelled, balanced dataset. Every review is cleaned with exactly the
same preprocessing as scraped reviews (default options), so the model sees the
same kind of tokens at training and prediction time.

Method (no test-set peeking)
----------------------------
1. Stratified 80/20 split: 1,600 training reviews, 400 held-out test reviews,
   both 50/50 positive/negative. random_state is fixed so results reproduce.
2. Hyperparameters are chosen by 5-fold cross-validation on the TRAINING split
   only (GridSearchCV): Laplace smoothing alpha, unigrams vs unigrams+bigrams,
   and the minimum document frequency.
3. The vectorizer lives inside the scikit-learn Pipeline, so in every CV fold it
   is fitted on that fold's training part only: no data leakage.
4. The best pipeline is refitted on all 1,600 training reviews and scored ONCE
   on the 400 test reviews. That score is what the app reports.

Multinomial Naive Bayes
-----------------------
    P(c | d) ∝ P(c) · Π_w P(w | c)^x_w
    P(w | c) = (weight of w in class c + alpha) / (total weight in c + alpha·|V|)

alpha > 0 is Laplace/additive smoothing: an unseen word doesn't zero the product.

Outputs (models/artifacts/, git-ignored, rebuilt by this script):
    sentiment_pipeline.joblib   the fitted TfidfVectorizer + MultinomialNB
    model_card.json             data, split, chosen hyperparameters, CV score,
                                test metrics, the words the model learned
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from evaluation.metrics import classification_metrics
from nlp.nltk_setup import ensure_nltk_data
from preprocessing.text_cleaner import CleanOptions, clean_review

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PIPELINE_PATH = ARTIFACTS / "sentiment_pipeline.joblib"
CARD_PATH = ARTIFACTS / "model_card.json"
CLEAN_CACHE = ARTIFACTS / "movie_reviews_clean.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
LABEL_NAMES = {"pos": "positive", "neg": "negative"}

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "nb__alpha": [0.1, 0.3, 1.0, 2.0, 5.0],
}


def cleaner_fingerprint() -> str:
    """
    Hash of the preprocessing code. Training and prediction must clean text
    identically, so the cleaned-corpus cache (and the model card) record which
    version of the cleaner produced them; any change to the cleaner invalidates
    the cache.
    """
    import preprocessing.text_cleaner as tc

    return hashlib.sha1(Path(tc.__file__).read_bytes()).hexdigest()[:12]


def load_corpus(progress=print) -> tuple[list[str], list[str]]:
    """Movie reviews as cleaned text + labels. Cleaned text is cached on disk."""
    ensure_nltk_data()
    from nltk.corpus import movie_reviews

    fingerprint = cleaner_fingerprint()
    if CLEAN_CACHE.exists():
        cached = json.loads(CLEAN_CACHE.read_text())
        if cached.get("cleaner") == fingerprint:
            return cached["texts"], cached["labels"]
        progress("Preprocessing code changed since the last run: re-cleaning the corpus")

    texts, labels = [], []
    ids = sorted(movie_reviews.fileids())
    t0 = time.time()
    for i, fid in enumerate(ids, 1):
        tokens = clean_review(movie_reviews.raw(fid), CleanOptions()).tokens
        texts.append(" ".join(tokens))
        labels.append(LABEL_NAMES[movie_reviews.categories(fid)[0]])
        if i % 250 == 0:
            progress(f"  cleaned {i}/{len(ids)} reviews ({time.time() - t0:.0f} s)")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    CLEAN_CACHE.write_text(json.dumps({"cleaner": fingerprint, "texts": texts, "labels": labels}))
    return texts, labels


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            # Text is pre-tokenized by our cleaner: split on spaces, change nothing.
            ("tfidf", TfidfVectorizer(tokenizer=str.split, preprocessor=None, lowercase=False, token_pattern=None)),
            ("nb", MultinomialNB()),
        ]
    )


def informative_words(pipeline: Pipeline, n: int = 25) -> dict:
    """
    Words with the largest log-probability ratio between classes:
        log P(w | positive) - log P(w | negative)
    Large positive values push a review towards "positive", and vice versa.
    """
    vocab = pipeline.named_steps["tfidf"].get_feature_names_out()
    nb: MultinomialNB = pipeline.named_steps["nb"]
    classes = list(nb.classes_)
    ratio = nb.feature_log_prob_[classes.index("positive")] - nb.feature_log_prob_[classes.index("negative")]
    order = np.argsort(ratio)
    return {
        "positive": [{"term": vocab[i], "log_ratio": round(float(ratio[i]), 3)} for i in order[::-1][:n]],
        "negative": [{"term": vocab[i], "log_ratio": round(float(ratio[i]), 3)} for i in order[:n]],
    }


def train(progress=print) -> dict:
    t0 = time.time()
    progress("Loading and cleaning NLTK Movie Reviews")
    texts, labels = load_corpus(progress)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
    )
    progress(f"Split: {len(X_train)} training, {len(X_test)} test reviews")

    progress("Choosing hyperparameters with 5-fold cross-validation on the training split")
    search = GridSearchCV(
        make_pipeline(),
        PARAM_GRID,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro",
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    best: Pipeline = search.best_estimator_   # already refitted on the whole training split

    progress("Scoring once on the held-out test split")
    y_pred = list(best.predict(X_test))
    test_metrics = classification_metrics(list(y_test), y_pred)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, PIPELINE_PATH)

    params = search.best_params_
    card = {
        "model": "TF-IDF + Multinomial Naive Bayes",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "preprocessing_fingerprint": cleaner_fingerprint(),
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "name": "NLTK Movie Reviews (Pang & Lee, 2004)",
            "size": len(texts),
            "class_counts": {l: labels.count(l) for l in ("positive", "negative")},
            "domain": "film reviews",
        },
        "split": {"train": len(X_train), "test": len(X_test), "test_size": TEST_SIZE, "stratified": True, "random_state": RANDOM_STATE},
        "hyperparameters": {
            "alpha": params["nb__alpha"],
            "ngram_range": list(params["tfidf__ngram_range"]),
            "min_df": params["tfidf__min_df"],
            "searched": {k.split("__")[1]: [list(v) if isinstance(v, tuple) else v for v in vals] for k, vals in PARAM_GRID.items()},
        },
        "cross_validation": {"folds": 5, "scoring": "macro F1", "best_score": round(float(search.best_score_), 4)},
        "vocabulary_size": int(len(best.named_steps["tfidf"].vocabulary_)),
        "test_metrics": test_metrics,
        "informative_words": informative_words(best),
        "training_seconds": round(time.time() - t0, 1),
    }
    CARD_PATH.write_text(json.dumps(card, indent=2))
    progress(
        f"Done in {card['training_seconds']} s: test accuracy {test_metrics['accuracy']:.3f}, "
        f"macro F1 {test_metrics['macro']['f1']:.3f} (alpha={params['nb__alpha']}, ngrams={params['tfidf__ngram_range']})"
    )
    return card


if __name__ == "__main__":
    train()
