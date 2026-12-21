"""Rebuild the manuscript tables and Figure 3 from the archived source data."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    scripts = Path(__file__).resolve().parent
    for script in ("table1.py", "statistics_paper.py", "table4.py", "figure3.py"):
        subprocess.run([sys.executable, scripts / script], check=True, cwd=scripts.parent)
    print("Results saved to", scripts.parent / "outputs")
