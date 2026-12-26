from triage.data import clean_text, class_counts, load_dataset, normalize_labels, split_dataset
from triage.config import TARGET_LABELS


def test_normalize_labels_ignores_metadata():
    assert normalize_labels(["Bug", "Needs Triage", "Low Priority"]) == {"bug"}
    assert normalize_labels(["docs/website", "toclose"]) == {"documentation"}
    assert normalize_labels(["bug", "question"]) == {"bug", "question"}


def test_clean_text_strips_html_url_and_mentions():
    text = clean_text("Crash <b>now</b>", "See https://example.com @alice\n\nTraceback here")
    assert "<b>" not in text
    assert "https://example.com" not in text
    assert "@alice" not in text
    assert "Crash now" in text
    assert "Traceback" in text


def test_clean_text_removes_fenced_code_by_default():
    text = clean_text("Fix save", "Before\n```python\nraise ValueError('x')\n```\nAfter")
    assert "raise ValueError" not in text
    assert "Fix save" in text


def test_processed_dataset_contract():
    df = load_dataset()
    assert len(df) == 610
    assert set(df["label"]).issubset(set(TARGET_LABELS))
    assert set(class_counts(df)) == set(TARGET_LABELS)
    assert df["id"].is_unique
    assert df["text"].str.len().min() > 0
    assert df["repo"].nunique() == 2


def test_split_is_deterministic_and_stratified():
    df = load_dataset()
    train1, test1 = split_dataset(df)
    train2, test2 = split_dataset(df)
    assert list(train1["id"]) == list(train2["id"])
    assert list(test1["id"]) == list(test2["id"])
    assert len(train1) + len(test1) == len(df)
    assert test1["label"].value_counts().to_dict() == {
        k: int(v) for k, v in test1["label"].value_counts().items()
    }
    assert set(train1["id"]).isdisjoint(set(test1["id"]))
