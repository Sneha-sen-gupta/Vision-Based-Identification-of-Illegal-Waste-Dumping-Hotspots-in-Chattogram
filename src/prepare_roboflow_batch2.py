from pathlib import Path
from PIL import Image

source = Path("data/raw_batch2/bin_images")
destination = Path("data/processed/roboflow_batch2_upload")

destination.mkdir(parents=True, exist_ok=True)

files = sorted(source.glob("*"))
count = 0

for index, file in enumerate(files, start=1):
    if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    image = Image.open(file).convert("RGB")
    output = destination / f"batch2_{index:03d}.jpg"

    image.save(output, "JPEG", quality=95)
    count += 1

print("Prepared images:", count)
print("Upload folder:", destination)
