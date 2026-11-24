"""Shared helpers for the corpus fetch scripts (standard library only)."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "ml4s-ai-traded-goods-corpus/0.1 (EPFL CS-433 student project)"


def get(url, params=None, retries=8, pause=3.0):
    """GET a URL and return the body as bytes, retrying on errors.

    On HTTP 429 it waits for the time the server gives in Retry-After.
    """
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as err:
            if attempt == retries - 1:
                raise
            wait = pause * (attempt + 1)
            if isinstance(err, urllib.error.HTTPError) and err.code == 429:
                wait = float(err.headers.get("Retry-After") or 15) + 5 * (attempt + 1)
            print(f"  retry {attempt + 1} in {wait:.0f}s after error: {err}", flush=True)
            time.sleep(wait)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
