"""Transparent keyword rules used as the rule baseline and first triage layer."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import TARGET_LABELS

# (regex, human-readable cue).  The regexes are intentionally small and
# readable: this is a baseline, not a claim that hard-coded rules can solve
# triage.  Title hits count double.
RULE_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "bug": [
        (r"\bcrash(?:es|ed|ing)?\b", "crash / crashed"),
        (r"\btraceback\b", "traceback"),
        (
            r"\b(?:exception|typeerror|valueerror|attributeerror|keyerror|importerror|assertionerror|runtimeerror)\b",
            "exception / TypeError / ValueError",
        ),
        (
            r"\b(?:error|errors|bug|bugs|broken|regression|fails?|failed|failing|failure)\b",
            "error / bug / broken / fail",
        ),
        (
            r"\b(?:not working|doesn'?t work|didn'?t work|won'?t work|not work)\b",
            "not working / doesn't work",
        ),
        (
            r"\b(?:freeze|freezes|freezing|hang|hangs|hanging|unresponsive)\b",
            "freeze / hang / unresponsive",
        ),
        (r"\b(?:wrong|incorrect|unexpected|invalid)\b", "wrong / unexpected / invalid"),
        (r"\b(?:segfault|panic|timeout|timed out)\b", "segfault / panic / timeout"),
    ],
    "enhancement": [
        (r"\bfeature request\b", "feature request"),
        (r"\bnew feature\b", "new feature"),
        (r"\benhancement\b", "enhancement"),
        (r"\bwould be (?:nice|great|useful|helpful|good)\b", "would be nice / useful"),
        (r"\bit would be (?:nice|great|useful|helpful|good)\b", "it would be nice / useful"),
        (r"\bplease add\b", "please add"),
        (r"\b(?:add|adds|adding) support for\b", "add support for"),
        (r"\bsupport for\b", "support for"),
        (
            r"\b(?:allow|enable|improve|improvement|suggest|proposal)\b",
            "allow / improve / suggest / proposal",
        ),
        (
            r"\b(?:add|adding) (?:a |an |the )?(?:option|feature|ability|support)\b",
            "add an option / feature / ability",
        ),
        (r"\bwishlist\b", "wishlist"),
    ],
    "documentation": [
        (r"\bdocs?\b", "docs / doc"),
        (r"\bdocumentation\b", "documentation"),
        (r"\bdocstring\b", "docstring"),
        (r"\breadme\b", "README"),
        (r"\btypo\b", "typo"),
        (r"\bwebsite\b", "website"),
        (r"\btutorial\b", "tutorial"),
        (r"\b(?:guide|documented|examples?)\b", "guide / documented / example"),
    ],
    "question": [
        (r"\bhow to\b", "how to"),
        (r"\bhow (?:do|can|should|would) (?:i|we|you)\b", "how do I / how can I"),
        (r"\bwhy (?:does|do|is|are|can'?t|doesn'?t)\b", "why does / why is"),
        (r"\bis it possible\b", "is it possible"),
        (r"\bcan i\b", "can I"),
        (r"\bwhat is\b", "what is"),
        (r"\bwhere (?:can|do|is)\b", "where can / where is"),
        (r"\bquestion\b", "question"),
        (r"\bhelp\b", "help"),
        (r"\bunclear\b", "unclear"),
        (r"\bconfused\b", "confused"),
        (r"\bnot sure\b", "not sure"),
        (r"\bunderstand\b", "understand"),
    ],
}

_COMPILED = {
    label: [(re.compile(pattern, re.IGNORECASE), display) for pattern, display in patterns]
    for label, patterns in RULE_PATTERNS.items()
}


@dataclass
class RulePrediction:
    label: str
    scores: dict[str, int]
    matched: list[str] = field(default_factory=list)
    covered: bool = True


def score_text(text: str) -> dict[str, int]:
    """Return per-label counts of matched rule patterns in text."""
    scores: dict[str, int] = {}
    for label in TARGET_LABELS:
        scores[label] = sum(1 for pattern, _ in _COMPILED[label] if pattern.search(text or ""))
    return scores


def predict_rule(title: str, body: str = "", *, fallback: str = "bug") -> RulePrediction:
    """Predict a label with keyword rules; title matches count twice.

    Deliberately a dumb baseline: if no rule matches, it falls back to the
    majority class and marks ``covered=False``.  The UI shows human-readable
    matched cues so the user can see why the rule spoke.
    """
    title = title or ""
    body = body or ""
    combined = title + "\n" + body
    title_scores = score_text(title)
    body_scores = score_text(body)
    scores = {
        label: 2 * title_scores.get(label, 0) + body_scores.get(label, 0)
        for label in TARGET_LABELS
    }
    best = max(scores, key=lambda k: (scores[k], -TARGET_LABELS.index(k)))
    if scores[best] == 0:
        return RulePrediction(label=fallback, scores=scores, matched=[], covered=False)

    matched: list[str] = []
    for label in TARGET_LABELS:
        for pattern, display in _COMPILED[label]:
            cue = f"{label}: {display}"
            if pattern.search(combined) and cue not in matched:
                matched.append(cue)
    return RulePrediction(label=best, scores=scores, matched=matched[:8], covered=True)
