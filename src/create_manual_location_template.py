
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "metadata" / "image_gps_report.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "metadata" / "manual_location_labels.csv"

# Read the report containing all 240 photographs
df = pd.read_csv(INPUT_FILE)

# Create a status column
df["location_status"] = df["gps_status"].map({
    "GPS found": "GPS already available",
    "GPS not found": "Location needs to be added",
    "GPS incomplete": "GPS incomplete - needs review",
    "Could not read": "Image needs inspection"
})

# Add columns for your manual location information
df["manual_area"] = ""
df["manual_address_or_landmark"] = ""
df["manual_confidence"] = ""
df["notes"] = ""

# Save the complete location template
columns = [
    "filename",
    "gps_status",
    "latitude",
    "longitude",
    "location_status",
    "manual_area",
    "manual_address_or_landmark",
    "manual_confidence",
    "notes"
]

df[columns].to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n===================================")
print("MANUAL LOCATION TEMPLATE CREATED")
print("===================================")
print("Total photographs:", len(df))
print("GPS already available:", (df["gps_status"] == "GPS found").sum())
print("GPS missing:", (df["gps_status"] == "GPS not found").sum())
print("GPS incomplete:", (df["gps_status"] == "GPS incomplete").sum())
print("-----------------------------------")
print("File saved at:")
print(OUTPUT_FILE)
print("===================================")
