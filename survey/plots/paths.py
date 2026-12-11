"""Where the figures and tables go: PAPER_DIR if set, else paper/."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(os.environ.get("PAPER_DIR") or ROOT / "paper")
FIGURES, TABLES = PAPER / "figures", PAPER / "tables"
