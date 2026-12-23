"""Create data/processed/scene_list.csv: one scene ID for every annotation image.

Scene IDs come from a thumbnail review, so they are provisional.
Photos that share a scene_id must go into the same train/val/test split.
"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "processed" / "annotation_images"
OUTPUT = ROOT / "data" / "processed" / "scene_list.csv"

# prefix -> {scene_id: photo numbers/times}
GROUPS = {
    "20261201_": {
        "A": "174717 174726",
        "B": "174841 174845 174853 174922 174928 174932",
        "C": "184943 184955 185016 185027 185031 185106 185108 185113",
    },
    "IMG_20261128_": {
        "D": "071238 071245 071446 071450",
        "E": "071939 072220 072226",
        "F": "072730 072735",
        "G": "072947 072952",
        "H": "073029 073034",
        "I": "073058 073116 073121",
        "J": "073334 073348",
        "K": "073504 073513",
        "L": "073920 073925 073936 073957 074001",
        "M": "075726 075739 075831 075844 075853",
        "N": "080052 080108 080113",
        "O": "080141 080147 080151",
        "P": "080225 080233 080241",
        "Q": "080507 080543 080554 080607",
        "R": "080726 080734 080749",
        "S": "080816 080826",
        "T": "081034 081044 081050",
        "U": "081410 081418 081427",
        "V": "081513",
        "W": "083047",
        "X": "083219 083241 083345 083357",
        "Y": "083235",
        "Z": "083454 083459",
        "AA": "083954 083957 084004 084010",
        "AB": "084153 084216 084245 084300",
        "AC": "085429 085439 085448",
        "AD": "100633 100707 100727 100743 100746 100839 100852 100904 100932 100952 100954",
        "AE": "102635 102649 102657 102727 102743 102750 102805",
        "AF": "104059 104108 104113",
        "AG": "104413 104432 104453 104517",
        "AH": "104925 105026",
        "AJ": "105104 105119 105128 105143 105147 105155",
        "AN": "105252 105255 105259",
        "AO": "111632 111637 111656 111714 111718",
    },
    "IMG_20261129_": {
        "AP": "213356 213401 213411 213442 213450",
    },
    "IMG_": {
        "AE": "4469 4470 4471",
        "AH": "4472 4473 4474 4475 4476 4477",
        "AJ": "4478 4479 4480 4481",
        "AK": "4490 4491 4492 4493 4494 4495 4496 4497 4498 4499",
        "AL": "4500 4501 4502 4503 4504 4505",
        "AM": "4506 4507 4508 4509",
        "AQ": "4510 4511",
        "AR": "4513 4514 4515 4516 4517 4518",
        "AS": "4519 4520 4521 4522 4523 4524 4525",
        "AT": "4526 4527 4528 4529 4530 4531 4532 4533 4534 4535 4536",
        "AU": "4537",
        "AV": "4538 4539 4540 4541 4542 4543 4544 4545",
        "AW": "4546 4547 4548",
        "AX": "4549 4550 4551",
        "AY": "4552 4553 4554",
        "AZ": "4555 4556",
        "BA": "4557 4558",
        "BB": "4559 4560 4561 4562 4563 4564 4565",
        "BC": "4566 4567 4568 4569 4570 4571 4572 4573 4574 4575",
        "BD": "4578 4579 4580 4581 4582 4583",
    },
}


def main():
    scenes = {}
    for prefix, groups in GROUPS.items():
        suffix = "_heic.jpg" if prefix == "IMG_" else "_jpg.jpg"
        for scene_id, keys in groups.items():
            for key in keys.split():
                scenes[f"{prefix}{key}{suffix}"] = scene_id

    images = sorted(p.name for p in IMAGE_DIR.glob("*.jpg"))
    missing = sorted(set(scenes) - set(images))
    unlisted = sorted(set(images) - set(scenes))

    print(f"Images in folder: {len(images)}")
    print(f"Images in scene map: {len(scenes)}")
    print(f"Scenes: {len(set(scenes.values()))}")
    print(f"Listed but not found: {len(missing)} {missing}")
    print(f"Found but not listed: {len(unlisted)} {unlisted}")

    if missing or unlisted:
        print("Problem found. CSV was NOT created.")
        return
    if OUTPUT.exists():
        print(f"{OUTPUT.name} already exists. It was NOT overwritten.")
        return

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "scene_id"])
        writer.writerows((name, scenes[name]) for name in images)

    largest = Counter(scenes.values()).most_common(3)
    print(f"Largest scenes: {largest}")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
