"""Shared helpers for the harvesting / classification pipeline."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAPER = ROOT / "paper"

CONTACT = os.environ.get("OPENALEX_MAILTO", "phhuyam@gmail.com")
USER_AGENT = f"awesome-speculative-decoding/0.1 (mailto:{CONTACT})"


def http_get(url: str, params: dict | None = None, retries: int = 6,
             backoff: float = 4.0, timeout: int = 45) -> str:
    """GET with polite retry/backoff. Raises on final failure."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            if "Rate exceeded" in body[:200]:
                raise urllib.error.HTTPError(url, 429, "Rate exceeded", {}, None)
            return body
        except Exception as exc:  # noqa: BLE001 - network layer, retry everything
            last = exc
            sleep = backoff * (attempt + 1)
            print(f"  ! {type(exc).__name__}: {exc} (retry in {sleep:.0f}s)", flush=True)
            time.sleep(sleep)
    raise RuntimeError(f"GET failed after {retries} attempts: {url}") from last


# --------------------------------------------------------------------------- #
# title normalisation / dedup
# --------------------------------------------------------------------------- #

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def norm_title(title: str) -> str:
    """Aggressive normalisation used as the dedup key across sources."""
    if not title:
        return ""
    t = unicodedata.normalize("NFKD", title)
    t = t.encode("ascii", "ignore").decode()
    t = re.sub(r"&amp;", "&", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.lower()
    t = _PUNCT.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def arxiv_id_of(text: str) -> str | None:
    """Extract a bare arXiv id (e.g. 2211.17192) from a url or string."""
    if not text:
        return None
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})", text)
    if m:
        return m.group(1)
    m = re.search(r"\b([0-9]{4}\.[0-9]{4,5})\b", text)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- #
# jsonl io
# --------------------------------------------------------------------------- #

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path.relative_to(ROOT)}")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
