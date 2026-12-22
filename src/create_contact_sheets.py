
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pillow_heif import register_heif_opener

# Enable HEIC image support
register_heif_opener()

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CSV_PATH = PROJECT_DIR / "data" / "metadata" / "manual_location_labels.csv"
OUTPUT_DIR = PROJECT_DIR / "reports" / "contact_sheets"

# Contact sheet settings
IMAGES_PER_SHEET = 30
COLUMNS = 5
THUMB_WIDTH = 220
THUMB_HEIGHT = 160
LABEL_HEIGHT = 35
PADDING = 15

# Read the saved location-labeling CSV
df = pd.read_csv(CSV_PATH)

# Select only photographs without GPS
missing_gps = df[
    df["location_status"] == "Location needs to be added"
]

print("=" * 45)
print("CREATING CONTACT SHEETS")
print("=" * 45)
print("Photographs without GPS:", len(missing_gps))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load a readable font
try:
    font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()

# Calculate sheet dimensions
CELL_WIDTH = THUMB_WIDTH + PADDING * 2
CELL_HEIGHT = THUMB_HEIGHT + LABEL_HEIGHT + PADDING * 2
ROWS = IMAGES_PER_SHEET // COLUMNS

SHEET_WIDTH = COLUMNS * CELL_WIDTH
SHEET_HEIGHT = ROWS * CELL_HEIGHT

# Create contact sheets
sheet_number = 1
image_count = 0
sheet = None
draw = None

for _, record in missing_gps.iterrows():

    filename = str(record["filename"])
    image_path = RAW_DIR / filename

    if not image_path.exists():
        print("WARNING: Image not found:", filename)
        continue

    try:
        with Image.open(image_path) as original:
            photo = original.convert("RGB")
            photo.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

        # Start a new sheet when needed
        if image_count % IMAGES_PER_SHEET == 0:
            if sheet is not None:
                output_path = (
                    OUTPUT_DIR / f"contact_sheet_{sheet_number}.jpg"
                )
                sheet.save(output_path, quality=90)
                print("Saved:", output_path.name)
                sheet_number += 1

            sheet = Image.new(
                "RGB",
                (SHEET_WIDTH, SHEET_HEIGHT),
                "white"
            )
            draw = ImageDraw.Draw(sheet)

        # Find image position
        position_in_sheet = image_count % IMAGES_PER_SHEET
        row = position_in_sheet // COLUMNS
        column = position_in_sheet % COLUMNS

        x = column * CELL_WIDTH + PADDING
        y = row * CELL_HEIGHT + PADDING

        # Center thumbnail
        image_x = x + (THUMB_WIDTH - photo.width) // 2
        image_y = y + (THUMB_HEIGHT - photo.height) // 2

        sheet.paste(photo, (image_x, image_y))

        # Add original filename
        draw.text(
            (x, y + THUMB_HEIGHT + 5),
            filename,
            fill="black",
            font=font
        )

        image_count += 1

    except Exception as error:
        print("WARNING: Could not process", filename, "-", error)

# Save the final sheet
if sheet is not None:
    output_path = OUTPUT_DIR / f"contact_sheet_{sheet_number}.jpg"
    sheet.save(output_path, quality=90)
    print("Saved:", output_path.name)

print("-" * 45)
print("CONTACT SHEET CREATION FINISHED")
print("Photographs processed:", image_count)
print("Output folder:", OUTPUT_DIR)
print("=" * 45)
