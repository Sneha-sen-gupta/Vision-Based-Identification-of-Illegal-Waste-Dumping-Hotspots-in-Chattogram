"""Create data/processed/dataset_v3 = original split + the batch2 photos in TRAIN only.

Validation and test stay exactly as before. The batch2 photos came from the web:
keep them private and record their sources.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
BASE = PROCESSED / "dataset_split"
EXPORT = PROCESSED / "roboflow_v4"
TARGET = PROCESSED / "dataset_v3"


def main():
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists. Nothing changed.")
    images = sorted(EXPORT.glob("*/images/batch2_*.jpg"))
    pairs = [(p, p.parent.parent / "labels" / (p.stem + ".txt")) for p in images]
    if len(pairs) != 15 or not all(label.exists() for _, label in pairs):
        raise SystemExit(f"Expected 15 batch2 images with labels, found {len(pairs)}.")

    counts = [0, 0]
    for _, label in pairs:
        for line in label.read_text().splitlines():
            if line.strip():
                if len(line.split()) != 5 or line.split()[0] not in ("0", "1"):
                    raise SystemExit(f"Unexpected label in {label.name}. Nothing created.")
                counts[int(line.split()[0])] += 1

    shutil.copytree(BASE, TARGET, ignore=shutil.ignore_patterns("*.cache"))
    for image, label in pairs:
        shutil.copy2(image, TARGET / "train" / "images" / image.name)
        shutil.copy2(label, TARGET / "train" / "labels" / label.name)

    for split in ("train", "val", "test"):
        print(f"{split}: {len(list((TARGET / split / 'images').glob('*.jpg')))} images")
    print(f"New boxes added to train: bin {counts[0]}, garbage_pile {counts[1]}")
    shutil.make_archive(str(TARGET), "zip", PROCESSED, TARGET.name)
    print(f"Zip for Colab: {TARGET}.zip")


if __name__ == "__main__":
    main()
