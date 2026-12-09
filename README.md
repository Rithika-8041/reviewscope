# ReviewScope

**Turn online reviews into meaningful insights.**

ReviewScope scrapes reviews from a URL, cleans the text, represents it with Bag of
Words and TF-IDF, classifies sentiment with Multinomial Naive Bayes, and finds
topics with LSA and LDA. Built as the NLP and Text Mining mini-project for the
Samsung Innovation Campus AI course.

> **Build status: Phase 7 of 9 complete.** One page: paste a Steam game or a
> static review page and ReviewScope collects the reviews, cleans them, builds
> BoW/TF-IDF matrices, classifies sentiment with a Multinomial Naive Bayes model
> trained on NLTK Movie Reviews (83% test accuracy) and finds topics with LDA
> and LSA. Results show a verdict, the topics people raise, sentiment over time,
> words typical of each side and every review with a word-by-word explanation,
> with model details and CSV/Markdown downloads at the end.
> See [Roadmap](#roadmap).

## Repository layout

```
reviewscope/
├── frontend/   Next.js 16 + TypeScript + Tailwind 4  → deploys to Vercel
├── backend/    FastAPI + NLP/ML pipeline (Python)    → deploys to Render
└── docs/
    └── ARCHITECTURE.md   system design, workflow, API contract, decisions
```

## Run it locally

Prerequisites: Python 3.12+, Node.js 20+.

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m nlp.nltk_setup             # one-time: downloads NLTK data into backend/nltk_data
python -m models.train_model         # one-time, ~1-2 min: trains the sentiment model
cp .env.example .env
uvicorn main:app --reload --port 8000
```

If you skip the training step, the first analysis trains the model itself (it
takes a minute once). The model retrains automatically if the preprocessing
code changes, so training and prediction always clean text the same way.

Open http://localhost:8000/docs for interactive API docs. Run the tests with:

```bash
pytest
```

Check real scraping from the command line (same code path as the app):

```bash
python -m scripts.smoke_scrape https://store.steampowered.com/app/1245620/ELDEN_RING/ 150
```

### 2. Frontend

```bash
cd frontend
npm install
cp .env.example .env.local           # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

Open http://localhost:3000. The status dot in the header shows whether the backend is
reachable.

## Environment variables

| Where    | Variable               | Example                                 | Purpose                              |
|----------|------------------------|-----------------------------------------|--------------------------------------|
| frontend | `NEXT_PUBLIC_API_URL`  | `https://reviewscope-api.onrender.com`  | Backend address the browser calls    |
| backend  | `ALLOWED_ORIGINS`      | `https://reviewscope.vercel.app`        | CORS allow-list (comma-separated)    |
| backend  | `ALLOWED_ORIGIN_REGEX` | `https://reviewscope-.*\.vercel\.app`   | Optional, for Vercel preview URLs    |
| backend  | `MAX_REVIEWS_LIMIT`    | `2000`                                  | Ceiling on reviews per job           |
| backend  | `DEFAULT_REVIEWS`      | `300`                                   | Default slider value                 |
| backend  | `PAGE_DELAY_SECONDS`   | `1.0`                                   | Pause between page requests          |
| backend  | `MAX_PAGES_GENERIC`    | `20`                                    | Page limit for the HTML crawler      |
| backend  | `MAX_RUNNING_JOBS`     | `3`                                     | Concurrent scraping jobs             |

`.env` and `.env.local` are git-ignored. Only the `.env.example` files are committed.

## Deployment (summary; full walkthrough in Phase 9)

- **Backend on Render:** new Web Service from the GitHub repo, root directory
  `backend`, build `pip install -r requirements.txt && python -m nlp.nltk_setup && python -m models.train_model`, start
  `uvicorn main:app --host 0.0.0.0 --port $PORT`, health check path `/health`.
  Set `ALLOWED_ORIGINS` to the Vercel URL.
- **Frontend on Vercel:** import the repo, root directory `frontend`, framework
  Next.js. Set `NEXT_PUBLIC_API_URL` to the Render URL, then redeploy.

Render's free tier sleeps after ~15 minutes idle; the first request afterwards
takes up to a minute. The frontend waits up to 60 s and shows the server status.

## Roadmap

| Phase | Scope                                                     | Status |
|-------|-----------------------------------------------------------|--------|
| 1     | Project structure, frontend design, URL validation        | Done   |
| 2     | Steam scraper (cursor pagination), generic scraper, jobs  | Done   |
| 3     | Text preprocessing                                        | Done   |
| 4     | Bag of Words, TF-IDF, n-grams                             | Done   |
| 5     | Naive Bayes training, evaluation, prediction              | Done   |
| 6     | LSA and LDA topic modelling                               | Done   |
| 7     | Dashboard charts and CSV/report export                    | Done   |
| 8     | Integration and testing                                   |        |
| 9     | GitHub and deployment                                     |        |

## Responsible scraping

ReviewScope only reads public pages, checks `robots.txt`, rate-limits itself,
and never bypasses logins, CAPTCHAs or paywalls. Sites whose terms forbid
scraping are refused up front. When scraping fails, it reports the failure; it
never generates reviews to fill the gap.
