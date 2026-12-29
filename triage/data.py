"""Load, clean and split the public GitHub issue sample."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    LABEL_MAP,
    PROCESSED_DIR,
    PROCESSED_FILE,
    RAW_DIR,
    RAW_SOURCES,
    SUMMARY_FILE,
    TARGET_LABELS,
)

_HTML_TAGS = re.compile(r"<[^>]+>")
_HTML_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
_URLS = re.compile(r"https?://\S+")
_MENTIONS = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]+")
_WHITESPACE = re.compile(r"\s+")
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)


def clean_text(title: str, body: str | None, *, keep_code: bool = False, max_body: int = 6000) -> str:
    """Return a readable, lower-noise string for rules and TF-IDF.

    We remove HTML, URLs, @mentions and (by default) fenced code blocks;
    inline code and markdown prose remain. The keyword rules receive the raw
    title/body separately, so they can still match code-related words.
    """
    title = (title or "").replace("\r", " ").strip()
    body = (body or "").replace("\r", " ").strip()

    def _clean(part: str) -> str:
        part = _HTML_COMMENTS.sub(" ", part)
        part = _HTML_TAGS.sub(" ", part)
        part = html.unescape(part)
        part = _URLS.sub(" ", part)
        part = _MENTIONS.sub(" ", part)
        if not keep_code:
            # Keep code signals, but remove long fenced blocks from the model
            # text; title + prose is usually cleaner.  Rules still see the
            # original body because they are computed before this truncation
            # in spirit; callers can pass keep_code=True when needed.
            part = _CODE_FENCE.sub(" ", part)
        part = _WHITESPACE.sub(" ", part).strip()
        return part

    title = _clean(title)
    body = _clean(body)
    if len(body) > max_body:
        body = body[:max_body].rstrip() + " …"
    return (title + "\n" + body).strip()


def normalize_labels(raw_labels: list[dict] | list[str]) -> set[str]:
    """Map original labels to the target taxonomy (ignore metadata labels)."""
    out: set[str] = set()
    for label in raw_labels or []:
        name = label.get("name") if isinstance(label, dict) else str(label)
        if name in LABEL_MAP:
            out.add(LABEL_MAP[name])
    return out


def prepare_dataset(raw_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    """Read raw API responses, keep single-target issues and write JSONL."""
    raw_dir = Path(raw_dir or RAW_DIR)
    out_dir = Path(out_dir or PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: dict[tuple[str, int], dict] = {}
    dup_count = 0
    pr_count = 0
    multi_target_count = 0

    for stem, (repo, source_label) in RAW_SOURCES.items():
        path = raw_dir / f"{stem}.json"
        if not path.exists():
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            continue
        for item in items:
            if "pull_request" in item:
                pr_count += 1
                continue
            targets = normalize_labels(item.get("labels", []))
            if len(targets) != 1:
                if len(targets) > 1:
                    multi_target_count += 1
                continue
            label = next(iter(targets))
            key = (repo, int(item["number"]))
            if key in records:
                dup_count += 1
                continue
            title = (item.get("title") or "").strip()
            body = (item.get("body") or "").strip()
            if not title:
                continue
            records[key] = {
                "id": f"{repo}#{item['number']}",
                "repo": repo,
                "number": int(item["number"]),
                "title": title,
                "body": body[:12000],
                "text": clean_text(title, body),
                "label": label,
                "source_label": source_label,
                "state": item.get("state", ""),
                "created_at": item.get("created_at", ""),
                "url": item.get("html_url", ""),
                "raw_labels": [
                    l.get("name") if isinstance(l, dict) else str(l)
                    for l in item.get("labels", [])
                ],
            }

    df = pd.DataFrame(records.values())
    if df.empty:
        raise RuntimeError(f"No raw issue files found under {raw_dir}")
    df = df.sort_values(["repo", "number"]).reset_index(drop=True)
    # Keep a stable column order.
    cols = [
        "id", "repo", "number", "title", "body", "text", "label",
        "source_label", "state", "created_at", "url", "raw_labels",
    ]
    df = df[cols]

    out_file = out_dir / "issues.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for row in df.to_dict(orient="records"):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_issues": int(len(df)),
        "by_label": {k: int(v) for k, v in df["label"].value_counts().items()},
        "by_repo_label": {
            f"{repo}|{label}": int(n)
            for (repo, label), n in df.groupby(["repo", "label"]).size().items()
        },
        "skipped_prs": int(pr_count),
        "skipped_multi_target": int(multi_target_count),
        "duplicates_removed": int(dup_count),
        "missing_body": int((df["body"].str.strip() == "").sum()),
        "raw_sources": sorted(RAW_SOURCES),
        "label_map": LABEL_MAP,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or PROCESSED_FILE)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/prepare_data.py` first."
        )
    df = pd.read_json(path, lines=True)
    # JSON lists are read as lists; ensure string dtypes are predictable.
    for col in ["id", "repo", "title", "body", "text", "label", "state", "created_at", "url"]:
        df[col] = df[col].fillna("").astype(str)
    df["number"] = df["number"].astype(int)
    return df


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split.  Random seed is fixed for reproducibility."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def class_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df["label"].value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in TARGET_LABELS}
