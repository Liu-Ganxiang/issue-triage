"""Re-download the labelled issue sample used by this project.

Usage:
    python scripts/fetch_issues.py
Optional: set GITHUB_TOKEN to raise the unauthenticated 60 requests/hour limit.

The raw API responses are written to data/raw/.  No user information is copied
into data/processed/; the processing script only keeps issue title/body/labels.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.config import RAW_DIR  # noqa: E402

# (owner, repo, label, file stem, page)
QUERIES = [
    ("gradio-app", "gradio", "bug", "gradio_bug", 1),
    ("gradio-app", "gradio", "docs/website", "gradio_docs", 1),
    ("gradio-app", "gradio", "enhancement", "gradio_enhancement", 1),
    ("scikit-learn", "scikit-learn", "Bug", "scikit-learn_bug", 1),
    ("scikit-learn", "scikit-learn", "Enhancement", "scikit-learn_enhancement", 1),
    ("scikit-learn", "scikit-learn", "Question", "scikit-learn_question", 1),
    ("scikit-learn", "scikit-learn", "Documentation", "scikit-learn_documentation", 1),
    ("scikit-learn", "scikit-learn", "Documentation", "scikit-learn_documentation_p2", 2),
    ("scikit-learn", "scikit-learn", "Documentation", "scikit-learn_documentation_p3", 3),
    ("scikit-learn", "scikit-learn", "Documentation", "scikit-learn_documentation_p4", 4),
]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "issue-triage-mvp",
        "Accept": "application/vnd.github+json",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for owner, repo, label, stem, page in QUERIES:
        url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        params = {
            "state": "all",
            "labels": label,
            "per_page": 100,
            "page": page,
            "sort": "created",
            "direction": "desc",
        }
        resp = requests.get(url, headers=headers, params=params, timeout=45)
        if resp.status_code != 200:
            print(f"SKIP {stem}: HTTP {resp.status_code} {resp.text[:120]}")
            continue
        items = resp.json()
        out = RAW_DIR / f"{stem}.json"
        out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(f"{stem}: {len(items)} items -> {out}")
        time.sleep(0.6)


if __name__ == "__main__":
    main()
