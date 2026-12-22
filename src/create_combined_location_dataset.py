
from pathlib import Path
import pandas as pd

# Find project folders
project = Path(__file__).resolve().parent.parent

input_file = (
    project / "data" / "metadata" / "manual_location_labels.csv"
)

output_folder = project / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "combined_location_dataset.csv"

# Read the original location records
df = pd.read_csv(input_file)

# Convert GPS values to numeric safely
latitude = pd.to_numeric(df["latitude"], errors="coerce")
longitude = pd.to_numeric(df["longitude"], errors="coerce")

# Check whether both GPS coordinates are valid
valid_gps = (
    latitude.notna()
    & longitude.notna()
    & latitude.between(-90, 90)
    & longitude.between(-180, 180)
)

# Read manual location labels
manual_location = (
    df["manual_address_or_landmark"]
    .fillna("")
    .astype(str)
    .str.strip()
)

known_manual = (
    manual_location.ne("")
    & manual_location.str.lower().ne("unknown")
)

# Create the combined location source
location_source = pd.Series(
    "Unknown",
    index=df.index,
    dtype="object"
)

# GPS takes priority when valid coordinates exist
location_source.loc[valid_gps] = "GPS"

# Otherwise use a known manual location
location_source.loc[
    ~valid_gps & known_manual
] = "Manual"

# Create the final dataset
combined = pd.DataFrame({
    "filename": df["filename"],
    "location_source": location_source,
    "manual_location_label": manual_location,
    "latitude": latitude.where(valid_gps),
    "longitude": longitude.where(valid_gps),
    "gps_status": df["gps_status"],
    "location_status": df["location_status"],
    "manual_confidence": df["manual_confidence"]
})

# Save the combined dataset
combined.to_csv(output_file, index=False)

# Display verification results
print("\n====================================")
print("COMBINED LOCATION DATASET CREATED")
print("====================================")

print("Total photographs:", len(combined))

print("\nLocation source summary:")
print(combined["location_source"].value_counts().to_string())

print("\nMissing filenames:", combined["filename"].isna().sum())

print(
    "Duplicate filenames:",
    combined["filename"].duplicated().sum()
)

print("\nOutput saved to:")
print(output_file)
