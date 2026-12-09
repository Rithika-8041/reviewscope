"""
Application settings, loaded from environment variables (or a local .env file).

Keeping configuration here means no URL, origin or limit is hardcoded elsewhere,
and nothing secret ever has to live in the Git repository. Copy `.env.example`
to `.env` for local development; on Render, set the same keys in the dashboard.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Comma-separated list of frontend origins allowed to call this API (CORS).
    # Local Next.js dev server by default; add your Vercel URL in production.
    allowed_origins: str = "http://localhost:3000"

    # Optional regex for extra origins, e.g. Vercel preview deployments:
    #   https://reviewscope-.*\.vercel\.app
    allowed_origin_regex: str | None = None

    # Hard ceiling on how many reviews one job may collect. Protects the free-tier
    # server (RAM/CPU) and the websites we scrape from excessive load.
    max_reviews_limit: int = 2000
    default_reviews: int = 300

    # Network behaviour for the scrapers.
    request_timeout_seconds: float = 15.0
    user_agent: str = "ReviewScopeBot/0.2 (+academic NLP mini-project; respectful crawler)"
    page_delay_seconds: float = 1.0      # pause between page requests (politeness)
    max_pages_generic: int = 20          # generic crawler never follows more pages than this
    max_html_bytes: int = 3_000_000      # refuse pages bigger than ~3 MB

    # Background jobs (kept in memory; see jobs.py).
    max_running_jobs: int = 3            # simultaneous scraping jobs across all users
    max_stored_jobs: int = 50            # oldest finished jobs are evicted beyond this
    job_ttl_minutes: int = 180           # finished jobs expire after this long

    @property
    def origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is read once per process."""
    return Settings()
