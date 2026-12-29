"""Build dataset_v3: new labels, SAME validation and test photos, the rest for training."""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OLD = DATA / "dataset_split"
OUT = DATA / "dataset_v3"
ZIP = Path.home() / "Downloads" / "chattogram-waste-detection.v5i.yolov8.zip"
RAW = DATA / "roboflow_v5"


def key(path):
    return path.name.split(".rf.")[0]


if not ZIP.is_file():
    raise SystemExit(f"Zip not found: {ZIP}")
for folder in (RAW, OUT):
    if folder.exists():
        shutil.rmtree(folder)
with zipfile.ZipFile(ZIP) as z:
    z.extractall(RAW)

held = {key(p): split for split in ("val", "test")
        for p in (OLD / split / "images").glob("*.jpg")}
images = sorted(RAW.glob("*/images/*.jpg"))
missing = set(held) - {key(p) for p in images}
if len(held) != 34 or missing:
    raise SystemExit(f"Val/test photos wrong: {len(held)} found, missing {sorted(missing)[:5]}")

names_line = next(l for l in (RAW / "data.yaml").read_text().splitlines()
                  if l.startswith("names:"))
counts = {s: [0, {}] for s in ("train", "val", "test")}
for image in images:
    split = held.get(key(image), "train")
    label = image.parent.parent / "labels" / (image.stem + ".txt")
    if not label.is_file():
        raise SystemExit(f"Label file missing: {image.name}")
    for kind, source in (("images", image), ("labels", label)):
        target = OUT / split / kind
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / source.name)
    counts[split][0] += 1
    for line in label.read_text().split("\n"):
        if line.strip():
            c = line.split()[0]
            counts[split][1][c] = counts[split][1].get(c, 0) + 1

(OUT / "data.yaml").write_text(
    "path: /content/dataset_v3\ntrain: train/images\nval: val/images\n"
    f"test: test/images\nnc: 2\n{names_line}\n")
shutil.make_archive(str(DATA / "dataset_v3"), "zip", DATA, "dataset_v3")

print(names_line)
for split, (n, boxes) in counts.items():
    print(f"{split:5} images: {n:3}  boxes by class id: {dict(sorted(boxes.items()))}")
print("Zip for Colab:", DATA / "dataset_v3.zip")
