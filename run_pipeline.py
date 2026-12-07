"""Run the full pipeline: clean -> analyse & model -> build dashboard."""
import runpy
from pathlib import Path

SRC = Path(__file__).parent / "src"
for step in ["clean", "analyze", "build_dashboard"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
