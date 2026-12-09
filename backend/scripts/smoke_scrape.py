"""
Live smoke test: scrape a real URL from the command line, without the web UI.

    cd backend
    python -m scripts.smoke_scrape https://store.steampowered.com/app/1245620/ELDEN_RING/ 150

Prints the summary and the first few reviews. Uses exactly the same validation
and scrapers as the API, so if this works, the app will too.
"""

import sys
import time

from scraper.errors import ScrapeError
from scraper.generic_scraper import scrape_generic
from scraper.steam_scraper import scrape_steam
from scraper.url_guard import UrlRejected, check_url


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    url = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    try:
        check = check_url(url)
    except UrlRejected as exc:
        print(f"URL rejected [{exc.code}]: {exc.message}")
        return 1
    print(f"Source: {check.label}\n")

    def progress(collected, pages, message):
        print(f"  [{pages:>2} pages] {collected:>5} reviews  {message}")

    start = time.time()
    try:
        if check.source == "steam":
            reviews, summary = scrape_steam(check.app_id, count, progress=progress)
        else:
            reviews, summary = scrape_generic(check.normalized_url, count, progress=progress)
    except ScrapeError as exc:
        print(f"\nScrape failed [{exc.code}]: {exc.message}")
        return 1

    print(f"\nCollected {len(reviews)} reviews in {time.time() - start:.1f} s")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print()
    for r in reviews[:3]:
        snippet = r.text.replace("\n", " ")[:160]
        print(f"- [{r.date[:10] if r.date else 'no date'}] ({r.source_label or 'no label'}) {snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
