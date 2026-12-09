"""
NLTK data management.

NLTK's tokenizer, stopword list, POS tagger and WordNet lemmatizer each need a
data package. They are downloaded into backend/nltk_data/ (git-ignored):

    python -m nlp.nltk_setup          # run once locally; Render runs it at build time

`ensure_nltk_data()` is also called lazily on first use, so a fresh checkout
still works if you forget, it's just slower the first time.
"""

from __future__ import annotations

import threading
from pathlib import Path

import nltk

NLTK_DIR = Path(__file__).resolve().parent.parent / "nltk_data"

# (package name, path nltk.data.find() uses to check it is installed)
RESOURCES = [
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    # Training data for the sentiment classifier (models/train_model.py)
    ("movie_reviews", "corpora/movie_reviews"),
]

if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

_lock = threading.Lock()
_ready = False


def _installed(path: str) -> bool:
    """
    True if the package is present, unzipped OR still zipped: NLTK leaves some
    packages (wordnet, omw-1.4) as .zip files and reads them in place, so a
    check for the folder alone would re-download them on every start.
    """
    for candidate in (path, f"{path}.zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_data(resources: list[tuple[str, str]] | None = None) -> None:
    """Download any missing NLTK packages into NLTK_DIR (thread-safe, once per process)."""
    global _ready
    if _ready and resources is None:
        return
    with _lock:
        missing = [name for name, path in (resources or RESOURCES) if not _installed(path)]
        if missing:
            NLTK_DIR.mkdir(parents=True, exist_ok=True)
            for name in missing:
                if not nltk.download(name, download_dir=str(NLTK_DIR), quiet=True):
                    raise RuntimeError(
                        f"Couldn't download the NLTK package '{name}'. Run `python -m nlp.nltk_setup` with internet access."
                    )
        if resources is None:
            _ready = True


if __name__ == "__main__":
    ensure_nltk_data()
    print(f"NLTK data ready in {NLTK_DIR}")
