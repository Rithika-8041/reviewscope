"""
N-grams and a bigram language model.

An n-gram is a run of n consecutive tokens: "waste money" is a bigram,
"not worth price" a trigram. Counting them recovers a little of the word
order that Bag of Words throws away, which is why "not good" can be told
apart from "good".

A bigram LANGUAGE MODEL estimates the probability of the next word given the
previous one, by maximum likelihood (MLE) from counts:

    P(w2 | w1) = count(w1 w2) / count(w1 followed by anything)

It is what predictive keyboards did before neural networks. Here it is used
to explore the reviews: "what do people write right after 'not'?"

Note: n-grams are built from the *cleaned* tokens, so stopwords are already
gone ("waste of money" appears as "waste money"). Bigrams never cross from one
review into the next.
"""

from __future__ import annotations

from collections import Counter


def ngrams(tokens: list[str], n: int):
    return zip(*(tokens[i:] for i in range(n)))


def top_ngrams(token_lists: list[list[str]], n: int, limit: int = 20) -> list[dict]:
    """Most frequent n-grams across all reviews, with how many reviews contain each."""
    counts: Counter = Counter()
    docs: Counter = Counter()
    for tokens in token_lists:
        grams = [" ".join(g) for g in ngrams(tokens, n)]
        counts.update(grams)
        docs.update(set(grams))
    return [
        {"ngram": g, "count": c, "doc_freq": docs[g]}
        for g, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    ]


def unigram_bigram_counts(token_lists: list[list[str]]) -> tuple[Counter, Counter]:
    """
    unigrams[w]       = how often w is followed by another word (the MLE denominator)
    bigrams[(w1, w2)] = how often w2 directly follows w1
    """
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    for tokens in token_lists:
        for w1, w2 in ngrams(tokens, 2):
            unigrams[w1] += 1
            bigrams[(w1, w2)] += 1
    return unigrams, bigrams


def next_word_distribution(unigrams: Counter, bigrams: Counter, word: str, limit: int = 12) -> dict:
    """P(next | word) for the most likely next words, by maximum likelihood."""
    total = unigrams.get(word, 0)
    if not total:
        return {"word": word, "total": 0, "next": []}
    followers = [(w2, c) for (w1, w2), c in bigrams.items() if w1 == word]
    followers.sort(key=lambda kv: (-kv[1], kv[0]))
    return {
        "word": word,
        "total": total,
        "next": [{"word": w2, "count": c, "probability": round(c / total, 4)} for w2, c in followers[:limit]],
    }
