"""Inject analysis results into the dashboard template -> docs/index.html (served by GitHub Pages)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = (ROOT / "reports" / "dashboard_data.json").read_text()
html = (Path(__file__).parent / "dashboard_template.html").read_text().replace("__DATA__", data)
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html)
print("Dashboard ->", ROOT / "docs" / "index.html", f"({len(html) / 1024:.0f} KB)")
