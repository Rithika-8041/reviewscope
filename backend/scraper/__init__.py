"""
Scraping layer.

Phase 1: url_guard (validation, source detection, SSRF protection).
Phase 2 adds steam_scraper.py and generic_scraper.py, both returning the same
review record shape so the NLP pipeline never cares where reviews came from.
"""
