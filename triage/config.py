from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

PROCESSED_FILE = PROCESSED_DIR / "issues.jsonl"
SUMMARY_FILE = PROCESSED_DIR / "summary.json"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"
FEEDBACK_FILE = DATA_DIR / "feedback.jsonl"

# Normalised target labels used by the MVP.
TARGET_LABELS = ("bug", "enhancement", "documentation", "question")
LABEL_DISPLAY = {
    "bug": "Bug / 故障",
    "enhancement": "Enhancement / 功能建议",
    "documentation": "Documentation / 文档",
    "question": "Question / 使用提问",
}
LABEL_COLOR = {
    "bug": "#d9534f",
    "enhancement": "#f0ad4e",
    "documentation": "#5bc0de",
    "question": "#5cb85c",
}

# Raw files downloaded from GitHub's issues API. Each stem maps to a repository
# and the target label represented by that query.
RAW_SOURCES = {
    "gradio_bug": ("gradio", "bug"),
    "gradio_enhancement": ("gradio", "enhancement"),
    "gradio_docs": ("gradio", "documentation"),
    "scikit-learn_bug": ("scikit-learn", "bug"),
    "scikit-learn_enhancement": ("scikit-learn", "enhancement"),
    "scikit-learn_question": ("scikit-learn", "question"),
    "scikit-learn_documentation": ("scikit-learn", "documentation"),
    "scikit-learn_documentation_p2": ("scikit-learn", "documentation"),
    "scikit-learn_documentation_p3": ("scikit-learn", "documentation"),
    "scikit-learn_documentation_p4": ("scikit-learn", "documentation"),
}

# The original GitHub labels that map to each normalised target label.
LABEL_MAP = {
    "bug": "bug",
    "Bug": "bug",
    "enhancement": "enhancement",
    "Enhancement": "enhancement",
    "docs/website": "documentation",
    "Documentation": "documentation",
    "Question": "question",
    "question": "question",
}

REPOS = {
    "gradio": {
        "full_name": "gradio-app/gradio",
        "url": "https://github.com/gradio-app/gradio",
    },
    "scikit-learn": {
        "full_name": "scikit-learn/scikit-learn",
        "url": "https://github.com/scikit-learn/scikit-learn",
    },
}
