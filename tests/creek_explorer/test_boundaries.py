"""What Creek Explorer may reach for, and the words its pages may use."""

import ast
import html
import re
from pathlib import Path

from strawberrywatch.creek_explorer import create_app

PACKAGE = Path(__file__).resolve().parents[2] / "strawberrywatch" / "creek_explorer"
OFF_LIMITS = (
    "strawberrywatch.anomalies",
    "strawberrywatch.serving",
    "strawberrywatch.models",
    "strawberrywatch.dashboard",
    "strawberrywatch.watch.decide",
)
STORE_CALLS = {"raw", "raw_first", "raw_flagged", "weather_rows", "last_ingest"}
WORDS = (
    "anomal",
    "alert",
    "unusual",
    "abnormal",
    "exceed",
    "unsafe",
    "polluted",
    "contaminat",
    "healthy",
    "violation",
    "score",
)
# The two places those words may appear, as they read on the page
TOP_BAR_ALERTS = '<a href="{{ links.alerts }}">Alerts</a>'
QUESTION = "What about the anomaly detection and alerting system aspect of StrawberryWatch?"
ANSWER = (
    "The official version runs on the Alerts page, behind a login for SCMG and EH&S only. "
    "The code is open source, so you can use it to set up your own. See StrawberryWatch on GitHub."
)


def _modules():
    return sorted(PACKAGE.glob("*.py"))


def test_it_imports_nothing_that_judges_readings():
    for path in _modules():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            for name in names:
                assert not name.startswith(OFF_LIMITS), f"{path.name} imports {name}"


def test_only_data_reads_the_store():
    for path in _modules():
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
            if name != "store":
                continue
            assert path.name == "data.py", f"{path.name} calls store.{node.func.attr}"
            assert node.func.attr in STORE_CALLS, f"data.py calls store.{node.func.attr}"


def test_every_route_is_read_only(tmp_path):
    from strawberrywatch.watch.store import Store

    app = create_app(store=Store(tmp_path))
    for rule in app.url_map.iter_rules():
        assert rule.methods <= {"GET", "HEAD", "OPTIONS"}, rule


def _visible_text(template, allowed=(QUESTION, ANSWER)):
    text = template.replace(TOP_BAR_ALERTS, "")
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    # A link inside a sentence leaves a space before the full stop once its tags are gone
    text = re.sub(r"\s+", " ", text).replace(" .", ".")
    for words in allowed:
        text = text.replace(words, "")
    return text


def test_templates_use_no_judging_words():
    for path in sorted((PACKAGE / "templates").glob("*.html")):
        text = _visible_text(path.read_text()).lower()
        for word in WORDS:
            assert word not in text, f"{path.name} says {word!r}"


def test_the_one_questions_entry_reads_exactly_as_approved():
    template = (PACKAGE / "templates" / "about.html").read_text()
    text = _visible_text(template, allowed=())
    assert text.count(QUESTION) == 1
    assert text.count(ANSWER) == 1


def test_wording_module_uses_no_judging_words():
    text = (PACKAGE / "wording.py").read_text().lower()
    for word in WORDS:
        assert word not in text, f"wording.py says {word!r}"


def test_codornices_never_shows(rendered):
    for page in rendered.values():
        assert "codornices" not in page.lower()


def test_every_page_says_the_data_is_provisional(rendered):
    for page in rendered.values():
        assert "All data is provisional" in page
