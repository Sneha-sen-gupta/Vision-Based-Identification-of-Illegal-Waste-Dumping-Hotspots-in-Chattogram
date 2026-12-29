"""Create data/processed/dataset_v2 = our split + selected external pile photos in TRAIN only.

External data: "Piles of garbage" by naki, Roboflow Universe, CC BY 4.0.
Its label id 0 (waste) becomes garbage_pile (id 1). Validation and test are unchanged.
"""
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
BASE = PROCESSED / "dataset_split"
EXTERNAL = PROCESSED / "external_piles"
INDEX = PROCESSED / "external_previews" / "index.csv"
TARGET = PROCESSED / "dataset_v2"

PICKS = [1, 5, 6, 11, 13, 18, 19, 25, 27, 32, 37, 50, 52, 55, 56, 62, 67, 70, 74, 80,
         81, 82, 84, 85, 89, 99, 101, 105, 109, 111, 114, 116, 117]


def to_box(values):
    """Accept x y w h, or a polygon outline, and return x y w h."""
    if len(values) == 4:
        return values
    xs, ys = values[::2], values[1::2]
    return [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
            max(xs) - min(xs), max(ys) - min(ys)]


def main():
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists. Nothing changed.")
    with INDEX.open(newline="", encoding="utf-8") as f:
        index = {int(r["number"]): r["image"] for r in csv.DictReader(f)}

    chosen = []
    for number in PICKS:
        image = EXTERNAL / Path(index[number].replace("\\", "/"))
        label = image.parent.parent / "labels" / (image.stem + ".txt")
        lines = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == "0":
                box = to_box([float(v) for v in parts[1:]])
                lines.append("1 " + " ".join(f"{v:.6f}" for v in box))
        if not image.exists() or not lines:
            raise SystemExit(f"Problem with picture #{number}. Nothing created.")
        chosen.append((number, image, lines))

    shutil.copytree(BASE, TARGET, ignore=shutil.ignore_patterns("*.cache"))
    for number, image, lines in chosen:
        shutil.copy2(image, TARGET / "train" / "images" / f"ext_{number:03d}.jpg")
        (TARGET / "train" / "labels" / f"ext_{number:03d}.txt").write_text("\n".join(lines) + "\n")

    for split in ("train", "val", "test"):
        print(f"{split}: {len(list((TARGET / split / 'images').glob('*.jpg')))} images")
    print(f"External images added to train: {len(chosen)}")
    shutil.make_archive(str(TARGET), "zip", PROCESSED, TARGET.name)
    print(f"Zip for Colab: {TARGET}.zip")


if __name__ == "__main__":
    main()
