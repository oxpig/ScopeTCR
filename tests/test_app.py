"""
Smoke tests for the Streamlit app.

These run the app script headlessly through Streamlit's own test harness, which
catches any exception raised while the page renders. Skipped when streamlit is
not installed (it lives in the optional 'web' extra).
"""

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit", reason="streamlit not installed")
from streamlit.testing.v1 import AppTest          # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"

MODE_SCREEN = "Screen the peptidome"
MODE_CUSTOM = "Score my own candidates"

pytestmark = pytest.mark.skipif(not APP.exists(), reason="app.py not found")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    return at


def test_app_renders_without_exception(app):
    assert not app.exception


def test_mode_selector_offers_both_modes(app):
    assert len(app.radio) >= 1
    assert list(app.radio[0].options) == [MODE_SCREEN, MODE_CUSTOM]


def test_screen_mode_has_single_uploader(app):
    uploaders = app.get("file_uploader")
    assert [u.label for u in uploaders] == ["Upload PDB file"]


def test_sidebar_has_one_angular_threshold(app):
    """The 0.25/0.30 pair collapsed into a single threshold."""
    labels = [n.label for n in app.number_input]
    assert "Angular threshold" in labels
    assert sum("ngular" in l for l in labels) == 1


def test_threshold_defaults_match_region_constants(app):
    import scopetcr.utils as _utils
    by_label = {n.label: n.value for n in app.number_input}
    assert by_label["Angular threshold"] == pytest.approx(_utils.REGION_ANGULAR_THRESH)
    assert by_label["High Priority threshold"] == pytest.approx(_utils.REGION_BLOSUM_THRESH)
    assert by_label["Sequence score floor"] == pytest.approx(_utils.REGION_BLOSUM_FLOOR)


def test_custom_mode_renders_two_uploaders():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.radio[0].set_value(MODE_CUSTOM).run()
    assert not at.exception
    assert [u.label for u in at.get("file_uploader")] == ["Target PDB", "Candidate PDBs"]


def test_no_em_dashes_in_rendered_labels(app):
    """Visible app text must not use em dashes."""
    texts = []
    texts += [n.label for n in app.number_input]
    texts += [r.label for r in app.radio]
    texts += [u.label for u in app.get("file_uploader")]
    texts += [m.value for m in app.markdown]
    texts += [c.value for c in app.caption]
    offenders = [t for t in texts if t and "—" in t]
    assert offenders == [], f"em dash found in: {offenders}"
