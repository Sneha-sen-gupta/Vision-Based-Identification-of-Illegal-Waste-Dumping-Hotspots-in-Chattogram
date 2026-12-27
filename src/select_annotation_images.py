"""Copy a first selection of images for annotation to data/processed/selected_images.

Picks were made from thumbnails, so they are provisional. Source images are not changed.
"""
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE = PROCESSED / "annotation_images"
TARGET = PROCESSED / "selected_images"
SCENE_LIST = PROCESSED / "scene_list.csv"

PICKS = {
    "20261201_": "174717 174841 174922 184955 185016 185113",
    "IMG_20261128_": """
        071238 071446 071939 072226 072730 072947 073029 073058 073116 073334 073348
        073504 073920 073957 074001 075726 075831 075853 080052 080113 080141 080147
        080225 080233 080507 080554 080607 080749 080816 081034 081044 081410 081427
        081513 083047 083219 083345 083357 083235 083454 083954 084004 084153 084245
        084300 085429 085439 100633 100727 100839 100954 102635 102743 102805 104059
        104108 104413 104453 104925 105104 105128 105155 105252 105259 111632 111714
    """,
    "IMG_20261129_": "213356 213411 213442",
    "IMG_": """
        4470 4474 4477 4478 4490 4493 4494 4497 4500 4505 4506 4508 4510 4511 4513
        4517 4519 4522 4525 4526 4531 4536 4537 4538 4540 4544 4546 4548 4549 4551
        4552 4554 4555 4556 4557 4559 4564 4568 4572 4574 4578 4582
    """,
}


def main():
    selected = []
    for prefix, keys in PICKS.items():
        suffix = "_heic.jpg" if prefix == "IMG_" else "_jpg.jpg"
        selected += [f"{prefix}{key}{suffix}" for key in keys.split()]

    with SCENE_LIST.open(newline="", encoding="utf-8") as f:
        scenes = {row["filename"]: row["scene_id"] for row in csv.DictReader(f)}

    missing = [n for n in selected if n not in scenes or not (SOURCE / n).exists()]
    if missing:
        print(f"Problem: {len(missing)} files not found: {missing}")
        return

    TARGET.mkdir(exist_ok=True)
    copied = 0
    for name in selected:
        if not (TARGET / name).exists():
            shutil.copy2(SOURCE / name, TARGET / name)
            copied += 1

    print(f"Selected: {len(set(selected))}")
    print(f"Scenes covered: {len({scenes[n] for n in selected})} of {len(set(scenes.values()))}")
    print(f"Newly copied: {copied}")
    print(f"Folder: {TARGET}")


if __name__ == "__main__":
    main()
