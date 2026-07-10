"""Thin client for the Legistar Web API (Philadelphia City Council instance).

Public, tokenless JSON API at https://webapi.legistar.com/v1/phila/.
Confirmed working 2026-07-10 — see README "Legistar access".
"""
from __future__ import annotations

import time
from typing import Any

import requests

BASE_URL = "https://webapi.legistar.com/v1/phila"
PAGE_SIZE = 1000  # Legistar caps responses at 1000 records per call


class LegistarClient:
    def __init__(self, base_url: str = BASE_URL, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def search_matters_by_title(self, term: str) -> list[dict]:
        """Search matters whose title contains `term` (case-sensitive substring, per Legistar's substringof)."""
        params = {"$filter": f"substringof('{term}',MatterTitle)"}
        return self._get("matters", params)

    def get_matter(self, matter_id: int) -> dict:
        return self._get(f"matters/{matter_id}")

    def get_matter_histories(self, matter_id: int) -> list[dict]:
        return self._get(f"matters/{matter_id}/histories")

    def get_matter_attachments(self, matter_id: int) -> list[dict]:
        """Full bill/resolution text lives in these PDF attachments — the
        `/texts` endpoint returns HTTP 405 for this client (confirmed
        2026-07-10), so attachments are the actual text source."""
        return self._get(f"matters/{matter_id}/attachments")

    def download_attachment(self, url: str) -> bytes:
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.content

    def iter_search_terms(self, terms: list[str], delay_seconds: float = 0.3):
        """Search multiple terms, de-duplicating matters by MatterId as they're found."""
        seen: dict[int, dict] = {}
        for term in terms:
            for matter in self.search_matters_by_title(term):
                seen[matter["MatterId"]] = matter
            time.sleep(delay_seconds)
        return list(seen.values())
