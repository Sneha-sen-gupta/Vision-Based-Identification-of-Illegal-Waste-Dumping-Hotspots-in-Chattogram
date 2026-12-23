
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "processed" / "annotation_images"
OUTPUT_DIR = PROJECT_DIR / "reports" / "visual_review"

IMAGES_PER_SHEET = 24
COLUMNS = 4
THUMB_WIDTH = 300
THUMB_HEIGHT = 220
LABEL_HEIGHT = 45
PADDING = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_files = sorted(INPUT_DIR.glob("*.jpg"))

try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()

cell_width = THUMB_WIDTH + PADDING * 2
cell_height = THUMB_HEIGHT + LABEL_HEIGHT + PADDING * 2

rows = IMAGES_PER_SHEET // COLUMNS

sheet_width = COLUMNS * cell_width
sheet_height = rows * cell_height

print("=" * 50)
print("CREATING CONTACT SHEETS FOR ALL 240 IMAGES")
print("=" * 50)
print("Images found:", len(image_files))

sheet_number = 1
processed = 0
failed = []

for start in range(0, len(image_files), IMAGES_PER_SHEET):

    batch = image_files[start:start + IMAGES_PER_SHEET]

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for position, image_path in enumerate(batch):

        try:
            with Image.open(image_path) as original:
                photo = original.convert("RGB")
                photo.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

            row = position // COLUMNS
            column = position % COLUMNS

            x = column * cell_width + PADDING
            y = row * cell_height + PADDING

            image_x = x + (THUMB_WIDTH - photo.width) // 2
            image_y = y + (THUMB_HEIGHT - photo.height) // 2

            sheet.paste(photo, (image_x, image_y))

            draw.text(
                (x, y + THUMB_HEIGHT + 5),
                image_path.name,
                fill="black",
                font=font
            )

            processed += 1

        except Exception as error:
            failed.append((image_path.name, str(error)))

    output_path = OUTPUT_DIR / f"visual_review_{sheet_number:02d}.jpg"
    sheet.save(output_path, quality=90)

    print("Saved:", output_path.name)
    sheet_number += 1

print("-" * 50)
print("Images processed:", processed)
print("Failed images:", len(failed))
print("Contact sheets created:", sheet_number - 1)
print("Output folder:", OUTPUT_DIR)

if failed:
    print("\nFAILED FILES:")
    for filename, error in failed:
        print(filename, "-", error)

print("=" * 50)
