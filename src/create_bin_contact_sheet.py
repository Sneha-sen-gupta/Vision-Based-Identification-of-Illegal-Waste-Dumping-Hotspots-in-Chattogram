from pathlib import Path
from PIL import Image, ImageDraw
import math

source = Path("data/raw_batch2/bin_images")
output = Path("reports/bin_batch2_review/bin_contact_sheet.jpg")

files = sorted(source.glob("*"))
files = [f for f in files if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

thumb_w, thumb_h = 320, 220
label_h = 45
columns = 3
rows = math.ceil(len(files) / columns)

sheet = Image.new(
    "RGB",
    (columns * thumb_w, rows * (thumb_h + label_h)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, file in enumerate(files):
    image = Image.open(file).convert("RGB")
    image.thumbnail((thumb_w - 10, thumb_h - 10))

    x = (index % columns) * thumb_w
    y = (index // columns) * (thumb_h + label_h)

    px = x + (thumb_w - image.width) // 2
    py = y + (thumb_h - image.height) // 2

    sheet.paste(image, (px, py))
    draw.text((x + 5, y + thumb_h + 5), file.name[:45], fill="black")

sheet.save(output, quality=95)

print("Contact sheet created:", output)
print("Images included:", len(files))
