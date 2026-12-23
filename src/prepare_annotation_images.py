
from pathlib import Path
from PIL import Image, ImageOps
import pillow_heif

# Enable HEIC support
pillow_heif.register_heif_opener()

# Project paths
project = Path(__file__).resolve().parent.parent
input_folder = project / "data" / "raw"
output_folder = (
    project / "data" / "processed" / "annotation_images"
)

output_folder.mkdir(parents=True, exist_ok=True)

supported_extensions = {".jpg", ".jpeg", ".heic"}

image_files = sorted([
    path for path in input_folder.iterdir()
    if path.is_file()
    and path.suffix.lower() in supported_extensions
])

total = len(image_files)
successful = 0
failed = []

print("\n======================================", flush=True)
print("PREPARING IMAGES FOR ANNOTATION", flush=True)
print("======================================", flush=True)
print("Images found:", total, flush=True)

for index, image_path in enumerate(image_files, start=1):

    print(
        f"\nProcessing {index}/{total}: {image_path.name}",
        flush=True
    )

    # Keep source extensions in output names to avoid
    # collisions between files with identical stems.
    output_name = (
        f"{image_path.stem}_{image_path.suffix[1:].lower()}.jpg"
    )
    output_path = output_folder / output_name

    try:
        with Image.open(image_path) as image:

            # Correct orientation and decode the image
            image = ImageOps.exif_transpose(image)

            # Convert to RGB
            image = image.convert("RGB")

            # Save JPG without original EXIF metadata
            image.save(
                output_path,
                format="JPEG",
                quality=90
            )

        successful += 1
        print("SUCCESS", flush=True)

    except Exception as error:
        failed.append((image_path.name, str(error)))
        print("FAILED:", error, flush=True)

print("\n======================================", flush=True)
print("IMAGE PREPARATION REPORT", flush=True)
print("======================================", flush=True)

print("Total images:", total)
print("Successfully prepared:", successful)
print("Failed:", len(failed))

if failed:
    print("\nFailed image details:")
    for filename, error in failed:
        print(filename, ":", error)

print("\nOutput folder:")
print(output_folder)

print("\nPreparation finished.")
