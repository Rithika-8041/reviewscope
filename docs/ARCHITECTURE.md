# ReviewScope architecture

## 1. Overview

ReviewScope is two separately deployed services:

| Service  | Tech                                                        | Host   | Why separate                                                                                      |
|----------|-------------------------------------------------------------|--------|---------------------------------------------------------------------------------------------------|
| frontend | Next.js 16 (App Router), TypeScript, Tailwind 4, Recharts, Lucide | Vercel | Static/edge-friendly UI. Vercel's serverless functions have size and time limits that NLTK + scikit-learn + long scraping jobs would break. |
| backend  | Python 3.12, FastAPI, Requests, BeautifulSoup, Pandas, NumPy, NLTK, scikit-learn | Render | A long-running Python process can hold a trained model in memory and run background jobs.          |

The browser talks to the backend directly over HTTPS/JSON. CORS on the backend
only admits the origins in `ALLOWED_ORIGINS`.

```
Browser (Next.js on Vercel)
   │  POST /api/jobs {url, max_reviews}         ──► job_id
   │  GET  /api/jobs/{id}   (poll every ~1.5 s) ──► status + per-stage progress
   │  GET  /api/jobs/{id}/… (results per stage)
   ▼
FastAPI on Render
   ├─ scraper/url_guard.py        validate, detect source, SSRF guard
   ├─ scraper/safe_http.py        connect-time IP check, safe redirects, size cap
   ├─ scraper/models.py           the common Review record
   ├─ scraper/steam_scraper.py    Steam appreviews API, cursor pagination
   ├─ scraper/generic_scraper.py  robots.txt, static HTML, rel=next pagination
   ├─ nlp/nltk_setup.py           downloads NLTK data (stopwords, WordNet, tagger, punkt)
   ├─ preprocessing/text_cleaner.py
   ├─ nlp/text_representation.py  BoW, TF-IDF, matrix sample, per-review vectors
   ├─ nlp/language_model.py       n-gram counts, bigram language model
   ├─ models/train_model.py       trains TF-IDF + MNB on NLTK movie_reviews, CV-tuned (build step)
   ├─ models/predict.py           loads the pipeline, predicts, explains, summarises
   ├─ topic_modeling/common.py    filtered vocabulary, k capping, examples, sentiment join
   ├─ topic_modeling/lsa.py, lda.py   TruncatedSVD; LDA with restarts + UMass coherence
   ├─ evaluation/metrics.py
   └─ jobs.py                     in-memory job store + background worker thread
```

## 2. Workflow of one job

1. **Validate** the URL (`url_guard.check_url`). Reject bad schemes, credentials,
   non-standard ports, private/loopback/link-local IPs, and known unsupported sites.
2. **Collect** with the matching adapter. Progress (`collected / target`) is
   written to the job after every page.
3. **Preprocess**: lowercase, strip HTML, strip URLs, letters only, collapse
   whitespace, tokenize, remove stopwords (keeping not/no/nor/never), lemmatize,
   drop duplicates and empties.
4. **Represent**: CountVectorizer (BoW) and TfidfVectorizer on the scraped corpus
   for display and topic modelling; n-gram frequencies.
5. **Classify**: transform cleaned reviews with the *saved* training vectorizer,
   predict with the saved MultinomialNB, keep `predict_proba`.
6. **Topics**: LSA = TruncatedSVD(TF-IDF); LDA = LatentDirichletAllocation(counts).
   Re-runnable with a different k.
7. **Aggregate** dashboard data and make exports available.

Long work runs in a background thread; HTTP requests never block on scraping.

## 3. API contract

Implemented now (Phases 1–6):

| Method | Path                          | Purpose                                                    |
|--------|-------------------------------|------------------------------------------------------------|
| GET    | `/health`                     | Liveness check                                             |
| GET    | `/api/capabilities`           | Which stages/sources this server actually runs             |
| POST   | `/api/validate-url`           | Validate + classify a URL (no fetching)                    |
| POST   | `/api/jobs`                   | Validate, then start scraping in the background (202)      |
| GET    | `/api/jobs/{id}`              | Status, progress, summary, activity log                    |
| POST   | `/api/jobs/{id}/cancel`       | Stop a running job, keeping what was collected             |
| GET    | `/api/jobs/{id}/reviews`      | Collected reviews: `offset`, `limit`, `q`, `label`, `sort` |
| GET    | `/api/jobs/{id}/preprocessing` | Options used, corpus stats, words/vocabulary after each step |
| GET    | `/api/jobs/{id}/preprocessing/rows` | Original vs cleaned per review: `status=all|kept|removed`, `q` |
| GET    | `/api/jobs/{id}/preprocessing/trace/{review_id}` | Every intermediate output for one review |
| POST   | `/api/jobs/{id}/preprocess`   | Re-run with `remove_stopwords`, `keep_negations`, `lemmatize` (202) |
| GET    | `/api/jobs/{id}/representation` | Matrix shape/sparsity, top BoW and TF-IDF terms, matrix sample, bigrams, trigrams |
| GET    | `/api/jobs/{id}/representation/vocabulary` | Every term: count, doc freq, idf (`q`, `sort`, paging) |
| GET    | `/api/jobs/{id}/representation/doc/{review_id}` | One review's TF-IDF vector: tf, idf, tf×idf, L2-normalised weight |
| GET    | `/api/jobs/{id}/representation/next?word=` | Bigram language model: P(next \| word) by MLE |
| GET    | `/api/model`                  | Model card: data, split, CV-chosen hyperparameters, **test** metrics, informative words |
| GET    | `/api/jobs/{id}/sentiment`    | Predictions summary + (separately) agreement with site labels |
| GET    | `/api/jobs/{id}/sentiment/reviews` | Per-review predictions: `label`, `agreement`, `sort`, paging |
| GET    | `/api/jobs/{id}/sentiment/explain/{review_id}` | Exact per-word contributions to the NB log-odds |
| POST   | `/api/jobs/{id}/sentiment`    | Re-run classification only (202) |
| GET    | `/api/jobs/{id}/topics`       | LSA and LDA topics: words, importance/prevalence, coherence, examples, sentiment split |
| POST   | `/api/jobs/{id}/topics`       | Re-run with `n_topics` (2–10) and `ignore_words` (202) |

A job runs a **pipeline of stages** (`jobs.PIPELINE`, now `scraping`,
`preprocessing`, `representation`, `sentiment`, `topics`); re-running a stage re-runs everything after it;
a stage that can't run on the data (topics with < 10 reviews) is marked `skipped`
with a reason and the job still completes; `GET /api/jobs/{id}` returns each stage's status and timing.
Stopping collection early still runs the later stages on what was collected.

Errors use `{"detail": {"code": "...", "message": "..."}}`: 404 `job_not_found`,
409 `not_ready` (stage results not available yet) or `busy` (re-run while running),
422 for rejected URLs (same codes as validate-url), 429 `busy` when the server is
already running `MAX_RUNNING_JOBS` jobs.

Dashboard and exports (Phase 7):

| Method | Path                                   | Notes |
|--------|----------------------------------------|-------|
| GET    | `/api/jobs/{id}/dashboard`             | `sentiment` (positive/negative), `date_from`, `date_to` (YYYY-MM-DD, inclusive). 409 until sentiment is done or while a stage is running; 422 `bad_dates`. |
| GET    | `/api/jobs/{id}/export/{kind}`         | `kind` ∈ `raw`, `cleaned`, `sentiment`, `topics`, `report`; sent as an attachment named `reviewscope-{id}-….csv/.md`. |

`GET /sentiment/reviews` also accepts `date_from`, `date_to` and `lda_topic`, so the
dashboard's review table follows the same filters as its charts.

## 4. Key design decisions

- **Model trained once, not per request.** `python -m models.train_model` runs in
  Render's build command and writes `models/artifacts/sentiment_pipeline.joblib`
  (TfidfVectorizer + MultinomialNB in one scikit-learn Pipeline) and
  `model_card.json` (data, split, hyperparameters, CV score, test metrics,
  informative words). Hyperparameters (alpha, n-gram range, min_df) are chosen by
  5-fold CV on the 1,600 training reviews; the 400 test reviews are scored once.
- **Train/predict consistency.** Training text is cleaned by the same
  `text_cleaner`; the card stores a hash of that file and the model retrains if it
  changes. If the user re-runs preprocessing with non-default options, the
  classifier still receives default-cleaned text.
- **Explainable predictions.** NB log-odds = prior + Σ tfidf_w · (log P(w|pos) −
  log P(w|neg)); `models/predict.explain` returns these terms exactly.
- **No data leakage.** The classifier's TfidfVectorizer is fit on the training
  split only. Scraped reviews are only `transform`ed.
- **Website labels are evaluation-only.** Steam's `voted_up` is stored as
  `source_label` and compared with predictions in a separate metric block.
- **Honest capability flags.** `/api/capabilities` tells the UI which stages exist,
  so the UI never pretends a feature works.
- **In-memory job store.** Simple and fine for a demo on a single Render instance.
  Restarts clear jobs; documented as a limitation (a DB is a future enhancement).
- **SSRF defence in depth.** `url_guard` validates at submit time. The generic
  scraper then uses `scraper/safe_http.py`: redirects are followed manually and
  each hop re-validated, and a custom urllib3 connection class resolves the host,
  rejects non-public IPs and connects to the vetted IP itself, which defeats DNS
  rebinding. TLS still verifies against the real hostname. Environment proxies
  are ignored so the IP check sees the true destination.
- **One review shape.** Both scrapers return `scraper.models.Review`, so later
  stages don't care about the source. Reviewer names/profiles are not collected.
- **Preprocessing keeps negations twice over.** not/no/nor/never are removed
  from NLTK's stopword list, *and* negative contractions (don't, didn't, and
  apostrophe-less dont/cant) are expanded to "do not" before punctuation is
  stripped, because NLTK's list also contains fragments like "don"/"didn".
- **POS-aware lemmatization.** Each review is POS-tagged on the full token list
  (before stopwords are removed, so the tagger has context) and the tag guides
  WordNet. A participle right after a linking word ("is not boring", "so
  disappointing") is treated as an adjective, so it isn't turned into a verb lemma.
- **Duplicates by cleaned text.** Scraping de-duplicates by site id; preprocessing
  additionally keeps one copy of reviews whose cleaned text is identical (e.g.
  hundreds of "Good game"). Removed rows stay visible with their reason.
- **Exploration matrices vs the classifier's matrix.** `nlp/text_representation.py`
  fits CountVectorizer and TfidfVectorizer on the scraped reviews (unsupervised,
  no labels, so no leakage) for display and topic modelling; the fitted sparse
  matrices stay in memory on the job. The sentiment model (Phase 5) has its own
  vectorizer fitted only on its training split.
- **Pre-tokenized input.** Vectorizers split on whitespace and change nothing else,
  so the columns are exactly the tokens preprocessing produced.
- **Topic models get their own vocabulary.** min_df = 2 (1 for < 30 reviews),
  max_df = 0.9, plus user-chosen words to ignore; k is lowered automatically when
  the data can't support it (`n_topics_used`).
- **LSA importance = share of σ².** TruncatedSVD doesn't centre the data, so
  `explained_variance_ratio_` of the first (average-review) component can be tiny
  despite the largest σ; it is reported but not used as importance.
- **LDA tuned for short texts.** doc_topic_prior α = 0.05 and best-of-3 random
  restarts by perplexity; on planted-theme corpora this raised purity from
  0.84 (worst case 0.73) to 1.0. UMass coherence is computed per topic from
  document co-occurrence (no gensim dependency).
- **Distinctive words = log-odds ratio with an informative Dirichlet prior**
  (Monroe, Colaresi & Quinn 2008), ranked by z-score. Raw frequency per side would
  put "game" on both lists; the prior (500 pseudo-counts spread by overall
  frequency) stops rare words winning by chance. Words need ≥ 3 occurrences. The
  lists always compare both sides, so they follow the date filter but not the
  sentiment filter.
- **Adaptive time buckets.** Day for spans ≤ 62 days, Monday-start week ≤ 730
  days, otherwise month; empty buckets are kept so gaps in time stay visible.
- **Dashboard is computed per request** from the job's in-memory results; nothing
  is cached, so filters are always consistent with the latest re-run.
- **CSV injection guard.** Cells starting with `= + - @`, tab or CR get a leading
  apostrophe (OWASP). Files are UTF-8 with BOM so Excel shows non-ASCII text.
  Exports always contain all reviews, not the filtered view.
- **Politeness.** robots.txt (including Crawl-delay) for generic sites, ≥1 s
  between pages, retries with exponential backoff on 429/5xx for Steam, an honest
  User-Agent, page and size caps.

## 5. Frontend structure

One page. With no `?job=` it shows the link box; with one it polls the job and
shows a single progress bar while it runs, then the results. The pipeline still
runs stage by stage on the server, but the UI doesn't present it as steps.

```
src/
  app/
    page.tsx           the whole app (renders analysis/Home inside Suspense)
    layout.tsx         header (wordmark, server status) and footer
  components/
    analysis/
      Home.tsx         picks intro / progress / error / results from the job's state
      AnalyzeForm.tsx  link box, examples, review count, English-only
      Progress.tsx     one bar weighted by stage, plain status line, Stop
      Results.tsx      loads sentiment, topics and dashboard data; lays out sections
      Verdict.tsx      verdict in words, counts, split bar, reviewers' own verdicts
      Topics.tsx       LDA topics: words, share, sentiment split, example
      FilterBar.tsx    sentiment and date filters for the sections below it
      OverTime.tsx     stacked bars per day/week/month (Recharts)
      WordLists.tsx    words typical of positive vs negative reviews
      ModelDetails.tsx disclosure, loaded on open: test metrics, agreement,
                       preprocessing stats, TF-IDF terms, n-grams, LSA, verdict bands
      Downloads.tsx    CSV and Markdown exports
      Section.tsx      report layout: heading column + content column
    sentiment/
      PredictionTable.tsx  every review, filters, "Why?" word contributions
      MetricsBlocks.tsx    score tiles and confusion matrix
  lib/
    api.ts             fetch wrapper, NEXT_PUBLIC_API_URL
    types.ts           mirrors backend/schemas.py
    useJobStatus.ts    polls a job while it is queued or running
    verdict.ts         verdict bands, topic names, display-only text clean-up
```

Old stage URLs (`/collect`, `/dashboard`, …) redirect to `/`, keeping `?job=`.

Design: an evening-blue page (`ink` #0b1a33) with a lighter blue for the few raised
surfaces (`panel`), off-white `paper` text, light-blue `signal` for actions and
neutral data, and `pos`/`neg` (teal/rose, CVD-checked) reserved for sentiment.
Literata (a reading serif) for headings and the verdict, Public Sans for the rest.
The verdict bar's grow-in is the only animation, and it respects reduced motion.
