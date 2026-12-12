"""Refresh the bundled report, chart and offline demo from the UI audit."""

import json
from pathlib import Path

from engine.audit import audit
from engine.ingest import demo_inputs
from engine.report import markdown
from ui.visuals import overview


def render():
    docs = Path(__file__).resolve().parents[2] / "docs"
    (docs / "assets").mkdir(parents=True, exist_ok=True)
    result = audit(demo_inputs())

    # The portable report contains only numeric labels and out-of-fold scores.
    page = docs / "demo.html"
    marker = '<script id="scores" type="application/json">'
    prefix, source = page.read_text(encoding="utf-8").split(marker)
    _, suffix = source.split("</script>", 1)
    rows = result.rows[["Actual", "A score", "B score"]].to_dict("split")["data"]
    scores = json.dumps(rows, allow_nan=False, separators=(",", ":"))
    page.write_text(prefix + marker + scores + "</script>" + suffix, encoding="utf-8")

    (docs / "example-report.md").write_text(markdown(result), encoding="utf-8")
    (docs / "assets/overview.svg").write_text(overview(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
