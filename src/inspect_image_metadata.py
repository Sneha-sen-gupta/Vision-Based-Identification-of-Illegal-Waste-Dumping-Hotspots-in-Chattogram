
import csv
import math
from pathlib import Path

from PIL import Image
from PIL.ExifTags import GPSTAGS
from pillow_heif import register_heif_opener

register_heif_opener()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_FOLDER = PROJECT_ROOT / "data" / "raw"
REPORT_FOLDER = PROJECT_ROOT / "data" / "metadata"
REPORT_FILE = REPORT_FOLDER / "image_gps_report.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".heic", ".png"}


def decode_reference(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")

    return str(value).replace("\x00", "").strip().upper()


def dms_to_decimal(dms, reference):
    values = [float(x) for x in dms]

    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid GPS coordinate values")

    degrees, minutes, seconds = values

    if degrees < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("Invalid GPS coordinate format")

    decimal = degrees + minutes / 60 + seconds / 3600

    if reference in ("S", "W"):
        decimal = -decimal

    return decimal


def inspect_image(image_path):
    result = {
        "filename": image_path.name,
        "format": image_path.suffix.lower(),
        "gps_metadata_present": "No",
        "gps_status": "GPS not found",
        "latitude": "",
        "longitude": "",
        "error": ""
    }

    try:
        with Image.open(image_path) as image:
            exif = image.getexif()
            gps_data = exif.get_ifd(34853)

            gps = {
                GPSTAGS.get(tag, tag): value
                for tag, value in gps_data.items()
            }

            if gps:
                result["gps_metadata_present"] = "Yes"

            latitude = gps.get("GPSLatitude")
            longitude = gps.get("GPSLongitude")
            latitude_ref = decode_reference(gps.get("GPSLatitudeRef", ""))
            longitude_ref = decode_reference(gps.get("GPSLongitudeRef", ""))

            if not gps:
                return result

            if latitude is None or longitude is None:
                result["gps_status"] = "GPS incomplete"
                return result

            if latitude_ref not in ("N", "S") or longitude_ref not in ("E", "W"):
                result["gps_status"] = "GPS incomplete"
                return result

            lat = dms_to_decimal(latitude, latitude_ref)
            lon = dms_to_decimal(longitude, longitude_ref)

            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                result["gps_status"] = "GPS incomplete"
                return result

            result["latitude"] = round(lat, 7)
            result["longitude"] = round(lon, 7)
            result["gps_status"] = "GPS found"

    except Exception as error:
        result["gps_status"] = "Could not read"
        result["error"] = str(error)

    return result


def main():
    REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        file for file in IMAGE_FOLDER.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    results = [inspect_image(file) for file in image_files]

    columns = [
        "filename",
        "format",
        "gps_metadata_present",
        "gps_status",
        "latitude",
        "longitude",
        "error"
    ]

    with open(REPORT_FILE, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    gps_found = sum(row["gps_status"] == "GPS found" for row in results)
    gps_incomplete = sum(row["gps_status"] == "GPS incomplete" for row in results)
    gps_not_found = sum(row["gps_status"] == "GPS not found" for row in results)
    could_not_read = sum(row["gps_status"] == "Could not read" for row in results)

    print("\n======================================")
    print("CORRECTED IMAGE GPS REPORT")
    print("======================================")
    print("Total images inspected:", len(results))
    print("Images with valid GPS:", gps_found)
    print("Images with incomplete/invalid GPS:", gps_incomplete)
    print("Images without GPS:", gps_not_found)
    print("Images that could not be read:", could_not_read)
    print("--------------------------------------")
    print("Report saved to:")
    print(REPORT_FILE)
    print("======================================")


if __name__ == "__main__":
    main()
