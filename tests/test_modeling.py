import json

from triage.config import METRICS_FILE, TARGET_LABELS
from triage.data import load_dataset, split_dataset
from triage.modeling import fit_model, predict_top_k, prediction_metrics, run_rules
from triage.retrieval import SimilarityIndex


def test_prediction_metrics_perfect():
    y = ["bug", "question", "documentation", "enhancement"]
    m = prediction_metrics(y, y)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["confusion_matrix"][0][0] == 1


def test_top3_probabilities_are_ordered_and_sum_to_one():
    df = load_dataset()
    train, test = split_dataset(df)
    model = fit_model(train)
    top3 = predict_top_k(model, test["text"].tolist()[:8], k=3)
    assert len(top3) == 8
    for row in top3:
        probs = [p for _, p in row]
        assert probs == sorted(probs, reverse=True)
        assert sum(probs) <= 1.0001
        assert all(lab in TARGET_LABELS for lab, _ in row)


def test_rule_baseline_is_weaker_than_model_in_artifacts():
    # The model should outperform the hand-written rules on this fixed split.
    m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    assert m["model_full"]["accuracy"] > m["rule"]["accuracy"]
    assert m["model_full"]["macro_f1"] > m["rule"]["macro_f1"]


def test_similarity_index_returns_neighbours_and_excludes_id():
    df = load_dataset()
    train, test = split_dataset(df)
    index = SimilarityIndex().fit(train)
    q = test.iloc[0]
    neighbours = index.search(q["text"], top_k=3, exclude_id=q["id"])
    assert len(neighbours) == 3
    assert all(n.id != q["id"] for n in neighbours)
    assert all(n.label in TARGET_LABELS for n in neighbours)
