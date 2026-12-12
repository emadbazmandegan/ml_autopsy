"""Rebuild the checked-in report and chart from the same audit as the UI."""

from pathlib import Path

from engine.audit import audit
from engine.ingest import demo_inputs
from engine.report import markdown
from ui.visuals import overview


def render():
    docs = Path(__file__).resolve().parents[2] / "docs"
    (docs / "assets").mkdir(parents=True, exist_ok=True)
    result = audit(demo_inputs())
    (docs / "example-report.md").write_text(markdown(result), encoding="utf-8")
    (docs / "assets/overview.svg").write_text(overview(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
