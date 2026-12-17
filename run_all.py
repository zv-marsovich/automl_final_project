"""
Запуск полного пайплайна: ETL -> Feature Engineering -> Train -> Plots.

Использование:
    python run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/01_etl_ingest.py",
    "src/02_feature_engineering.py",
    "src/03_train_model.py",
    "src/04_visualization.py",
    "scripts/make_report.py",   # опциональный: генерация отчёта Word (pypandoc)
]


def main() -> None:
    for i, step in enumerate(STEPS, 1):
        t0 = time.time()
        print(f"\n{'='*70}\nSTEP {i}/{len(STEPS)}: {step}\n{'='*70}")
        res = subprocess.run([sys.executable, str(ROOT / step)])
        if res.returncode != 0:
            print(f"[RUN] step {step} failed with code {res.returncode}")
            sys.exit(res.returncode)
        print(f"[RUN] {step} done in {time.time()-t0:.1f}s")
    print("\n[RUN] pipeline finished successfully. Artifacts: data/object_storage")


if __name__ == "__main__":
    main()
