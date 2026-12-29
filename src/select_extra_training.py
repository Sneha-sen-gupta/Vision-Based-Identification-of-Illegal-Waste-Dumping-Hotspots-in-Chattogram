"""Copy unused photos from TRAINING scenes only, so validation/test stay unseen."""
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SOURCE = DATA / "annotation_images"
SELECTED = DATA / "selected_images"
SPLIT = DATA / "dataset_split"
OUT = DATA / "extra_selected"


def original_name(split_file):
    # "X_jpg_jpg.rf.<hash>.jpg" -> "X_jpg.jpg"
    stem = split_file.name.split(".rf.")[0]
    if stem.endswith("_jpg"):
        stem = stem[:-4]
    return stem + ".jpg"


for folder in (SOURCE, SELECTED, SPLIT):
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

with open(DATA / "scene_list.csv", newline="", encoding="utf-8-sig") as f:
    scene_of = {r["filename"]: r["scene_id"] for r in csv.DictReader(f)}

scenes = {}
for split in ("train", "val", "test"):
    names = [original_name(p) for p in (SPLIT / split / "images").glob("*.jpg")]
    unknown = [n for n in names if n not in scene_of]
    if unknown or not names:
        raise SystemExit(f"Could not match {split} files to scenes: {unknown[:5]}")
    scenes[split] = {scene_of[n] for n in names}

held_out = scenes["val"] | scenes["test"]
if scenes["train"] & held_out:
    raise SystemExit("A scene is in both train and val/test. Stopping.")

used = {p.name for p in SELECTED.glob("*.jpg")}
extra = sorted(n for n, s in scene_of.items()
               if s in scenes["train"] and n not in used)
missing = [n for n in extra if not (SOURCE / n).is_file()]
if missing:
    raise SystemExit(f"Missing in annotation_images: {missing[:5]}")

OUT.mkdir(exist_ok=True)
for name in extra:
    shutil.copy2(SOURCE / name, OUT / ("extra_" + name))

print("Scenes  train:", len(scenes["train"]), " val:", len(scenes["val"]),
      " test:", len(scenes["test"]))
print("Extra training photos copied:", len(extra))
print("Folder:", OUT)
