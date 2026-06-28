"""
run_all.py
Runs the full Pakistan DHS pipeline end to end.

Before running, place the ten survey files in data/raw/ :
  2012-13 : PKIR61FL.DTA PKBR61FL.DTA PKKR61FL.DTA PKHR61FL.DTA PKPR61FL.DTA
  2017-18 : PKIR71FL.DTA PKKR71FL.DTA PKHR71FL.DTA PKPR71FL.DTA  (births reconstructed from IR)

Then:
  pip install -r requirements.txt
  python run_all.py
  cd report && pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
"""
import subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
STEPS = [
    "01_extract_child_mortality.py",
    "02_mortality_rates.py",
    "03_maternal_and_nutrition.py",
    "04_build_kg.py",
    "05_figures.py",
    "06_gnn_txgnn.py",
]

def main():
    for s in STEPS:
        print(f"\n{'='*70}\nRunning {s}\n{'='*70}")
        t0 = time.time()
        r = subprocess.run([sys.executable, str(BASE / "scripts" / s)])
        if r.returncode != 0:
            print(f"Step {s} failed with code {r.returncode}.")
            sys.exit(r.returncode)
        print(f"Finished {s} in {time.time()-t0:.1f}s")
    print("\nAll steps complete. Outputs are in output/ and the paper in report/.")

if __name__ == "__main__":
    main()
