
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_FILE = PROJECT_ROOT / "data" / "metadata" / "image_gps_report.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "geotagged_images.csv"

# Read the corrected GPS report
df = pd.read_csv(REPORT_FILE)

# Keep only photographs with valid GPS coordinates
gps_df = df[df["gps_status"] == "GPS found"].copy()

# Convert coordinates into numerical values
gps_df["latitude"] = pd.to_numeric(gps_df["latitude"], errors="coerce")
gps_df["longitude"] = pd.to_numeric(gps_df["longitude"], errors="coerce")

# Remove any records with missing or invalid coordinates
gps_df = gps_df.dropna(subset=["latitude", "longitude"])

gps_df = gps_df[
    gps_df["latitude"].between(-90, 90)
    & gps_df["longitude"].between(-180, 180)
]

# Keep only the useful columns
gps_df = gps_df[["filename", "latitude", "longitude"]]

# Save the clean dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
gps_df.to_csv(OUTPUT_FILE, index=False)

# Calculate unique locations
unique_locations = gps_df[["latitude", "longitude"]].drop_duplicates()

print("\n====================================")
print("CLEAN GPS DATASET CREATED")
print("====================================")
print("Photographs with valid GPS:", len(gps_df))
print("Unique GPS coordinate pairs:", len(unique_locations))
print("Repeated-location photographs:", len(gps_df) - len(unique_locations))
print("------------------------------------")
print("Saved to:", OUTPUT_FILE)
print("====================================")
