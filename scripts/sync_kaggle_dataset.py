"""Refresh kaggle_dataset/ so all three generators can be uploaded as one Kaggle dataset.

    python scripts/sync_kaggle_dataset.py

- weather_gen_a.py <- copied from backend/weather_gen.py
- weather_gen_c.py <- copied from weather_gen.py (repo root)
- weather_gen_b.py is left as it is: it is the module form of
  notebooks/bdd100k_weather_augmentation.ipynb and has no other copy to sync from.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "kaggle_dataset"

COPIES = {
    ROOT / "backend" / "weather_gen.py": DEST / "weather_gen_a.py",
    ROOT / "weather_gen.py": DEST / "weather_gen_c.py",
}

for src, dst in COPIES.items():
    shutil.copyfile(src, dst)
    print(f"{src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
print("kept", (DEST / "weather_gen_b.py").relative_to(ROOT))
