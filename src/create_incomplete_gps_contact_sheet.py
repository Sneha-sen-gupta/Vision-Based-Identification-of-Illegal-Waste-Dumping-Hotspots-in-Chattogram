
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Project folders
project = Path(__file__).resolve().parent.parent
raw_folder = project / "data" / "raw"
output_folder = project / "reports" / "contact_sheets"

output_folder.mkdir(parents=True, exist_ok=True)

# The 16 photographs with incomplete GPS
filenames = [
    "20261201_174717.jpg",
    "20261201_174726.jpg",
    "20261201_174841.jpg",
    "20261201_174845.jpg",
    "20261201_174853.jpg",
    "20261201_174922.jpg",
    "20261201_174928.jpg",
    "20261201_174932.jpg",
    "20261201_184943.jpg",
    "20261201_184955.jpg",
    "20261201_185016.jpg",
    "20261201_185027.jpg",
    "20261201_185031.jpg",
    "20261201_185106.jpg",
    "20261201_185108.jpg",
    "20261201_185113.jpg",
]

# Contact sheet layout
columns = 4
rows = 4
cell_width = 320
image_height = 220
label_height = 45

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * (image_height + label_height)),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 16)
except OSError:
    font = ImageFont.load_default()

processed = 0

for index, filename in enumerate(filenames):

    image_path = raw_folder / filename

    if not image_path.exists():
        print("FILE NOT FOUND:", filename)
        continue

    with Image.open(image_path) as original:
        image = original.convert("RGB")
        image.thumbnail((cell_width - 20, image_height - 20))

        column = index % columns
        row = index // columns

        x = column * cell_width
        y = row * (image_height + label_height)

        # Center the photograph inside its cell
        image_x = x + (cell_width - image.width) // 2
        image_y = y + (image_height - image.height) // 2

        sheet.paste(image, (image_x, image_y))

        # Filename below photograph
        draw.text(
            (x + 8, y + image_height + 8),
            filename,
            fill="black",
            font=font
        )

        processed += 1

output_path = output_folder / "contact_sheet_5_incomplete_gps.jpg"
sheet.save(output_path, quality=95)

print("\nCONTACT SHEET 5 CREATED")
print("Photographs processed:", processed)
print("Output:", output_path)
