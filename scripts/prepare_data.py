"""Build data/processed/issues.jsonl from the raw GitHub API snapshots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.data import prepare_dataset  # noqa: E402


def main() -> None:
    df = prepare_dataset()
    summary = json.loads((ROOT / "data" / "processed" / "summary.json").read_text(encoding="utf-8"))
    print(f"Prepared {len(df)} single-label issues -> data/processed/issues.jsonl")
    print("By label:", summary["by_label"])
    print("By repo/label:", summary["by_repo_label"])
    print(
        "Skipped:",
        f"PRs={summary['skipped_prs']}, multi-target={summary['skipped_multi_target']}, "
        f"duplicates={summary['duplicates_removed']}, missing_body={summary['missing_body']}",
    )


if __name__ == "__main__":
    main()
