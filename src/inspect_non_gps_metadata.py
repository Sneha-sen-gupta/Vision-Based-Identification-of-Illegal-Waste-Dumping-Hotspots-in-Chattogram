
import csv
from pathlib import Path

from PIL import Image
from PIL.ExifTags import TAGS
from pillow_heif import register_heif_opener

register_heif_opener()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_FOLDER = PROJECT_ROOT / "data" / "raw"
GPS_REPORT = PROJECT_ROOT / "data" / "metadata" / "image_gps_report.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "metadata" / "image_non_gps_metadata.csv"


def get_metadata(image_path):
    result = {
        "filename": image_path.name,
        "date_time_original": "",
        "date_time_digitized": "",
        "date_time": "",
        "camera_make": "",
        "camera_model": "",
        "error": ""
    }

    try:
        with Image.open(image_path) as image:
            exif = image.getexif()

            # Read general EXIF information
            general = {
                TAGS.get(tag, tag): value
                for tag, value in exif.items()
            }

            # Read detailed EXIF information
            detailed = {
                TAGS.get(tag, tag): value
                for tag, value in exif.get_ifd(34665).items()
            }

            result["date_time_original"] = str(
                detailed.get("DateTimeOriginal", "")
            )

            result["date_time_digitized"] = str(
                detailed.get("DateTimeDigitized", "")
            )

            result["date_time"] = str(
                general.get("DateTime", "")
            )

            result["camera_make"] = str(
                general.get("Make", "")
            )

            result["camera_model"] = str(
                general.get("Model", "")
            )

    except Exception as error:
        result["error"] = str(error)

    return result


def main():
    gps_df = []

    with open(GPS_REPORT, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["gps_status"] != "GPS found":
                gps_df.append(row["filename"])

    results = []

    for filename in gps_df:
        image_path = IMAGE_FOLDER / filename

        if image_path.exists():
            results.append(get_metadata(image_path))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "filename",
        "date_time_original",
        "date_time_digitized",
        "date_time",
        "camera_make",
        "camera_model",
        "error"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print("\n====================================")
    print("NON-GPS METADATA INSPECTION")
    print("====================================")
    print("Photographs checked:", len(results))
    print(
        "Photos with original date:",
        sum(bool(row["date_time_original"]) for row in results)
    )
    print(
        "Photos with camera information:",
        sum(bool(row["camera_make"] or row["camera_model"]) for row in results)
    )
    print("------------------------------------")
    print("Report saved to:")
    print(OUTPUT_FILE)
    print("====================================")


if __name__ == "__main__":
    main()
