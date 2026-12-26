"""Train baselines, evaluate on a fixed split, and write artifacts/metrics.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.config import ARTIFACTS_DIR, METRICS_FILE, TARGET_LABELS  # noqa: E402
from triage.data import class_counts, load_dataset, split_dataset  # noqa: E402
from triage.modeling import (  # noqa: E402
    cross_repo_transfer,
    evaluate_test_set,
    fit_model,
    predict_top_k,
)
from triage.retrieval import SimilarityIndex, label_agreement_at_k  # noqa: E402


def main() -> None:
    df = load_dataset()
    train, test = split_dataset(df)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results = evaluate_test_set(train, test)
    rule = results["rule"]
    full = results["model_full"]
    title = results["model_title_only"]

    # Retrieval proxy + a few concrete examples for the UI/readme.
    index = SimilarityIndex().fit(train)
    agreement = label_agreement_at_k(index, test, k=5)
    model = fit_model(train, text_col="text")
    top3 = predict_top_k(model, test["text"].tolist(), k=3)
    examples = []
    for i, row in enumerate(test.itertuples(index=False)):
        examples.append(
            {
                "id": row.id,
                "title": row.title,
                "true_label": row.label,
                "predicted": top3[i][0][0] if top3[i] else "",
                "confidence": round(top3[i][0][1], 4) if top3[i] else 0.0,
                "top3": [(lab, round(p, 4)) for lab, p in top3[i]],
            }
        )
    # Keep a handful of misclassified examples for error analysis.
    errors = [e for e in examples if e["predicted"] != e["true_label"]][:10]

    cross = {}
    for src, tgt in [("gradio", "scikit-learn"), ("scikit-learn", "gradio")]:
        cross[f"{src}->{tgt}"] = cross_repo_transfer(df, source_repo=src, target_repo=tgt)

    metrics = {
        "dataset": {
            "total": int(len(df)),
            "train": int(len(train)),
            "test": int(len(test)),
            "by_label": class_counts(df),
            "by_repo": {k: int(v) for k, v in df["repo"].value_counts().items()},
            "by_repo_label": {
                f"{repo}|{label}": int(n)
                for (repo, label), n in df.groupby(["repo", "label"]).size().items()
            },
            "missing_body": int((df["body"].str.strip() == "").sum()),
        },
        "split": {"test_size": 0.2, "random_state": 42, "stratified_by": "label"},
        "rule": rule,
        "model_full": full,
        "model_title_only": title,
        "retrieval": {"same_label_at_5": agreement, "indexed_train_issues": int(len(train))},
        "cross_repo": cross,
        "sample_predictions": examples[:30],
        "model_errors": errors,
        "label_display": {
            "bug": "Bug / 故障",
            "enhancement": "Enhancement / 功能建议",
            "documentation": "Documentation / 文档",
            "question": "Question / 使用提问",
        },
        "limits": [
            "610 single-label issues sampled from GitHub label queries; labels are maintainer labels, not gold-standard truth.",
            "Question labels only come from scikit-learn; documentation mostly comes from Gradio; cross-repo transfer is limited.",
            "Random stratified split may put near-duplicate issues in both train and test; no temporal/group split in MVP.",
            "Rules and model only route/suggest; a human confirm step is required in the UI.",
            "Similarity uses same-label@5 as a rough proxy, not a duplicate-detection benchmark.",
        ],
    }
    METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Dataset: {len(df)} issues; train={len(train)}, test={len(test)}")
    print("Class counts:", class_counts(df))
    print(
        f"Rule baseline: acc={rule['accuracy']:.3f}, macro-F1={rule['macro_f1']:.3f}, "
        f"coverage={rule['rule_coverage']:.2f}, covered-acc={rule['rule_accuracy_on_covered']:.3f}"
    )
    print(f"Model title-only: acc={title['accuracy']:.3f}, macro-F1={title['macro_f1']:.3f}")
    print(f"Model full: acc={full['accuracy']:.3f}, macro-F1={full['macro_f1']:.3f}")
    print(f"Retrieval same-label@5: {agreement:.3f}")
    for key, val in cross.items():
        if "metrics" in val:
            m = val["metrics"]
            print(f"Cross-repo {key}: n={val['test_n']}, acc={m['accuracy']:.3f}, macro-F1={m['macro_f1']:.3f}")
    print(f"Wrote {METRICS_FILE}")
    print("Sample errors:")
    for e in errors[:5]:
        print(f"  {e['id']} true={e['true_label']} pred={e['predicted']} conf={e['confidence']:.2f} :: {e['title'][:90]}")


if __name__ == "__main__":
    main()
