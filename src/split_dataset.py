"""Split the Roboflow export into train/val/test so that no scene crosses splits.

Input:  data/processed/roboflow_v1 and data/processed/scene_list.csv
Output: data/processed/dataset_split  (images, labels, data.yaml, split_manifest.csv)
The split uses a fixed random seed, so it is repeatable.
"""
import csv
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE = PROCESSED / "roboflow_v1"
TARGET = PROCESSED / "dataset_split"
SCENE_LIST = PROCESSED / "scene_list.csv"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASSES = ["bin", "garbage_pile"]  # same order as Roboflow's data.yaml
SEED, TRIALS = 42, 20000


def simplify(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_items():
    with SCENE_LIST.open(newline="", encoding="utf-8") as f:
        scenes = {simplify(r["filename"]): r["scene_id"] for r in csv.DictReader(f)}
    items = []
    for image in sorted(SOURCE.glob("*/images/*.jpg")):
        label = image.parent.parent / "labels" / (image.stem + ".txt")
        original = simplify(image.name.split(".rf.")[0])
        if original not in scenes or not label.exists():
            raise SystemExit(f"Cannot match scene or label for {image.name}. Nothing created.")
        ids = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
        items.append({"image": image, "label": label, "scene": scenes[original],
                      "counts": [1, ids.count(0), ids.count(1), int(not ids)]})
    return items


def find_split(groups):
    """Try many scene assignments; keep the one closest to the target ratios."""
    names = sorted(groups)
    totals = [sum(groups[n][i] for n in names) for i in range(4)]
    rng = random.Random(SEED)
    best, best_score = None, float("inf")
    for _ in range(TRIALS):
        rng.shuffle(names)
        a = round(len(names) * rng.uniform(0.62, 0.76))
        b = a + (len(names) - a) // 2
        parts = {"train": names[:a], "val": names[a:b], "test": names[b:]}
        score = 0.0
        for split, members in parts.items():
            for i, weight in enumerate([2.0, 1.0, 1.0, 0.3]):
                share = sum(groups[n][i] for n in members) / max(totals[i], 1)
                score += weight * abs(share - RATIOS[split])
            # val and test need bins from at least 3 different scenes if possible
            score += max(0, 3 - sum(groups[n][1] > 0 for n in members))
        if score < best_score:
            best, best_score = {n: s for s, members in parts.items() for n in members}, score
    return best


def main():
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists. Nothing changed.")
    items = load_items()
    groups = {}
    for item in items:
        total = groups.setdefault(item["scene"], [0, 0, 0, 0])
        for i, value in enumerate(item["counts"]):
            total[i] += value
    assignment = find_split(groups)

    for split in RATIOS:
        (TARGET / split / "images").mkdir(parents=True)
        (TARGET / split / "labels").mkdir(parents=True)
    with (TARGET / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "scene_id", "split"])
        for item in items:
            split = assignment[item["scene"]]
            shutil.copy2(item["image"], TARGET / split / "images" / item["image"].name)
            shutil.copy2(item["label"], TARGET / split / "labels" / item["label"].name)
            writer.writerow([item["image"].name, item["scene"], split])

    yaml = ["train: train/images", "val: val/images", "test: test/images",
            f"nc: {len(CLASSES)}", f"names: {CLASSES}"]
    (TARGET / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    print(f"{'split':<7}{'scenes':>7}{'images':>8}{'bin':>6}{'pile':>6}{'empty':>7}{'bin scenes':>12}")
    for split in RATIOS:
        members = [n for n in groups if assignment[n] == split]
        c = [sum(groups[n][i] for n in members) for i in range(4)]
        bins = sum(groups[n][1] > 0 for n in members)
        print(f"{split:<7}{len(members):>7}{c[0]:>8}{c[1]:>6}{c[2]:>6}{c[3]:>7}{bins:>12}")


if __name__ == "__main__":
    main()
