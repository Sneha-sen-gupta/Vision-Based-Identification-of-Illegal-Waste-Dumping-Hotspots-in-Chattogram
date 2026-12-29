"""Make numbered preview sheets of the downloaded dataset with its boxes drawn.

Red box = label id 0, blue box = label id 1. Nothing in the dataset is changed.
"""
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "external_piles"
OUTPUT = ROOT / "data" / "processed" / "external_previews"
COLOURS = {0: (255, 0, 0), 1: (0, 90, 255)}
COLUMNS, ROWS, SIZE = 4, 6, 320


def main():
    images = sorted(SOURCE.glob("*/images/*.jpg"))
    if not images:
        raise SystemExit(f"No images found in {SOURCE}")
    random.Random(42).shuffle(images)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    index, per_sheet = [], COLUMNS * ROWS
    for start in range(0, len(images), per_sheet):
        sheet = Image.new("RGB", (COLUMNS * SIZE, ROWS * (SIZE + 22)), "white")
        for i, path in enumerate(images[start:start + per_sheet]):
            number = start + i + 1
            image = Image.open(path).convert("RGB")
            image.thumbnail((SIZE, SIZE))
            pen = ImageDraw.Draw(image)
            label = path.parent.parent / "labels" / (path.stem + ".txt")
            for line in label.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                values = [float(v) for v in parts[1:]]
                if len(values) == 4:
                    x, y, w, h = values
                    box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
                else:  # polygon outline: use its surrounding rectangle
                    box = (min(values[::2]), min(values[1::2]),
                           max(values[::2]), max(values[1::2]))
                pen.rectangle([box[0] * image.width, box[1] * image.height,
                               box[2] * image.width, box[3] * image.height],
                              outline=COLOURS.get(int(parts[0]), (0, 200, 0)), width=3)
            x0, y0 = (i % COLUMNS) * SIZE, (i // COLUMNS) * (SIZE + 22)
            sheet.paste(image, (x0, y0))
            ImageDraw.Draw(sheet).text((x0 + 6, y0 + SIZE + 4), f"#{number}", fill="black")
            index.append([number, str(path.relative_to(SOURCE))])
        sheet.save(OUTPUT / f"sheet_{start // per_sheet + 1:02d}.jpg", quality=90)
    with (OUTPUT / "index.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["number", "image"], *index])
    print(f"Images: {len(images)}   Sheets: {(len(images) - 1) // per_sheet + 1}")
    print(f"Folder: {OUTPUT}")


if __name__ == "__main__":
    main()
