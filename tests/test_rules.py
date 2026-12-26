from triage.rules import predict_rule, score_text


def test_bug_rule_hits_crash_and_traceback():
    p = predict_rule("App crashes with TypeError", "Traceback ... ValueError: bad value")
    assert p.label == "bug"
    assert p.covered
    assert p.scores["bug"] >= 3


def test_documentation_rule():
    p = predict_rule("Fix typo in README", "The docs guide has a broken link on the website")
    assert p.label == "documentation"
    assert p.covered


def test_enhancement_rule():
    p = predict_rule("Feature request: add support for dark mode", "It would be nice to have a dark theme")
    assert p.label == "enhancement"
    assert p.covered


def test_question_rule():
    p = predict_rule("How to configure the client?", "I am confused about the options; where can I find a guide?")
    assert p.label == "question"
    assert p.covered


def test_fallback_marks_uncovered():
    p = predict_rule("Refactor internal helper", "Rename local variable")
    assert p.covered is False
    assert p.label == "bug"  # majority-class fallback


def test_title_has_more_weight_than_body():
    p = predict_rule("Crash on save", "This is a documentation typo and docs guide question")
    assert p.scores["bug"] >= 2
    # title's bug hit counts twice; body has documentation/question hits
    assert p.scores["bug"] == 2
