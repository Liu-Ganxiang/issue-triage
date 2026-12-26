"""Rule baseline, TF-IDF + logistic-regression model and evaluation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import TARGET_LABELS
from .rules import predict_rule


def build_pipeline(*, random_state: int = 42) -> Pipeline:
    """Word + character n-gram TF-IDF followed by class-balanced logistic regression."""
    word = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        max_features=20000,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        max_features=20000,
    )
    features = FeatureUnion([("word", word), ("char", char)])
    clf = LogisticRegression(
        max_iter=2000,
        C=2.0,
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline([("features", features), ("clf", clf)])


def fit_model(
    train: pd.DataFrame,
    *,
    text_col: str = "text",
    random_state: int = 42,
) -> Pipeline:
    model = build_pipeline(random_state=random_state)
    model.fit(train[text_col].tolist(), train["label"].tolist())
    return model


def predict_top_k(model: Pipeline, texts: Iterable[str], k: int = 3) -> list[list[tuple[str, float]]]:
    """Return [(label, probability), ...] ordered by probability for each text."""
    texts = list(texts)
    if not texts:
        return []
    probs = model.predict_proba(texts)
    classes = list(model.classes_)
    out: list[list[tuple[str, float]]] = []
    for row in probs:
        order = np.argsort(row)[::-1][:k]
        out.append([(classes[i], float(row[i])) for i in order])
    return out


def prediction_metrics(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: Iterable[str] | None = None,
) -> dict:
    y_true = list(y_true)
    y_pred = list(y_pred)
    labels = list(labels) if labels is not None else list(TARGET_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "n": len(y_true),
    }


@dataclass
class RuleRun:
    labels: list[str]
    covered: list[bool]
    predictions: list[object]


def run_rules(df: pd.DataFrame) -> RuleRun:
    preds = [predict_rule(t, b) for t, b in zip(df["title"].tolist(), df["body"].tolist())]
    return RuleRun(
        labels=[p.label for p in preds],
        covered=[p.covered for p in preds],
        predictions=preds,
    )


def evaluate_rules(df: pd.DataFrame) -> dict:
    run = run_rules(df)
    metrics = prediction_metrics(df["label"].tolist(), run.labels)
    covered = np.array(run.covered, dtype=bool)
    covered_acc = float(
        accuracy_score(
            np.array(df["label"].tolist(), dtype=object)[covered],
            np.array(run.labels, dtype=object)[covered],
        )
    ) if covered.any() else 0.0
    metrics.update(
        {
            "rule_coverage": float(covered.mean()) if len(covered) else 0.0,
            "rule_accuracy_on_covered": covered_acc,
            "rule_covered_n": int(covered.sum()),
        }
    )
    return metrics


def evaluate_model(model: Pipeline, df: pd.DataFrame, *, text_col: str = "text") -> dict:
    y_pred = model.predict(df[text_col].tolist())
    return prediction_metrics(df["label"].tolist(), y_pred)


def evaluate_test_set(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Run all headline baselines on one fixed split."""
    rule_metrics = evaluate_rules(test)

    model_full = fit_model(train, text_col="text")
    full_metrics = evaluate_model(model_full, test, text_col="text")

    model_title = fit_model(train, text_col="title")
    title_metrics = evaluate_model(model_title, test, text_col="title")

    return {
        "rule": rule_metrics,
        "model_full": full_metrics,
        "model_title_only": title_metrics,
    }


def cross_repo_transfer(
    df: pd.DataFrame,
    *,
    source_repo: str,
    target_repo: str,
    labels: tuple[str, ...] = ("bug", "enhancement", "documentation"),
) -> dict:
    """Train on one repo and test on another for labels present in both.

    Question is excluded because Gradio does not use that label in our sample.
    """
    sub = df[df["label"].isin(labels)]
    train = sub[sub["repo"] == source_repo]
    test = sub[sub["repo"] == target_repo]
    if train.empty or test.empty:
        return {"error": "empty split"}
    model = fit_model(train, text_col="text")
    pred = model.predict(test["text"].tolist())
    metrics = prediction_metrics(test["label"].tolist(), pred, labels=labels)
    return {
        "source": source_repo,
        "target": target_repo,
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "metrics": metrics,
    }
