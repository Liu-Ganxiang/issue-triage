"""Similar-issue retrieval using lexical TF-IDF cosine similarity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


@dataclass
class SimilarIssue:
    id: str
    repo: str
    number: int
    title: str
    label: str
    state: str
    url: str
    score: float


class SimilarityIndex:
    """A small in-memory index over historical issues.

    We use word + character TF-IDF and cosine similarity. This is classic
    information retrieval, not a trained classifier; it works offline and is
    deterministic.
    """

    def __init__(self) -> None:
        self.df: pd.DataFrame | None = None
        self.vectorizer = None
        self.matrix = None

    def fit(self, df: pd.DataFrame) -> "SimilarityIndex":
        self.df = df.reset_index(drop=True).copy()
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.9,
                        sublinear_tf=True,
                        max_features=20000,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        lowercase=True,
                        ngram_range=(3, 5),
                        min_df=2,
                        max_df=0.9,
                        sublinear_tf=True,
                        max_features=20000,
                    ),
                ),
            ]
        )
        self.matrix = self.vectorizer.fit_transform(self.df["text"].tolist())
        return self

    def search(
        self,
        text: str,
        *,
        top_k: int = 5,
        exclude_id: str | None = None,
    ) -> list[SimilarIssue]:
        if self.df is None or self.vectorizer is None or self.matrix is None:
            raise RuntimeError("SimilarityIndex.fit() must be called before search()")
        q = self.vectorizer.transform([text])
        # TF-IDF vectors are L2-normalised; dot product == cosine similarity.
        scores = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(scores)[::-1]
        out: list[SimilarIssue] = []
        for idx in order:
            row = self.df.iloc[int(idx)]
            if exclude_id and row["id"] == exclude_id:
                continue
            out.append(
                SimilarIssue(
                    id=str(row["id"]),
                    repo=str(row["repo"]),
                    number=int(row["number"]),
                    title=str(row["title"]),
                    label=str(row["label"]),
                    state=str(row["state"]),
                    url=str(row["url"]),
                    score=float(scores[idx]),
                )
            )
            if len(out) >= top_k:
                break
        return out


def label_agreement_at_k(
    index: SimilarityIndex,
    test: pd.DataFrame,
    *,
    k: int = 5,
) -> float:
    """Weak proxy for retrieval quality: fraction of top-k neighbours with same label.

    This is NOT a duplicate-detection metric.  It only tells us whether the
    retrieved neighbours tend to belong to the same triage class.
    """
    hits = 0
    total = 0
    for row in test.itertuples(index=False):
        neighbours = index.search(str(row.text), top_k=k, exclude_id=str(row.id))
        if not neighbours:
            continue
        hits += sum(1 for n in neighbours if n.label == row.label)
        total += len(neighbours)
    return float(hits / total) if total else 0.0
