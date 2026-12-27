"""Upload a photo, detect bins and garbage piles, apply the project rule, record reports.

Run from the project folder:  streamlit run app/streamlit_app.py
Photos are not saved. Reports go to data/processed/dumping_reports.csv.
"""
import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dumping_rules import ASK, ILLEGAL, PARTIAL, judge  # noqa: E402

MODEL_PATH = ROOT / "models" / "longer" / "weights" / "best.pt"
REPORTS = ROOT / "data" / "processed" / "dumping_reports.csv"
FIELDS = ["saved_at", "status", "latitude", "longitude", "location_source", "place_name"]
CONF, IOU = 0.5, 0.5  # chosen on the validation set

register_heif_opener()


def read_gps(image):
    """Return (latitude, longitude) from the photo's metadata, or None."""
    try:
        gps = image.getexif().get_ifd(0x8825)

        def degrees(value, ref):
            d, m, s = (float(v) for v in value)
            result = d + m / 60 + s / 3600
            return -result if ref in ("S", "W") else result

        lat, lon = degrees(gps[2], gps[1]), degrees(gps[4], gps[3])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    valid = -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0, 0)
    return (lat, lon) if valid else None


def save_report(row):
    REPORTS.parent.mkdir(parents=True, exist_ok=True)
    is_new = not REPORTS.exists()
    with REPORTS.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


@st.cache_data(show_spinner="Looking up the place name...")
def lookup_place(lat, lon):
    """Ask OpenStreetMap (Nominatim) for the address at these coordinates."""
    query = urllib.parse.urlencode({"format": "jsonv2", "lat": lat, "lon": lon,
                                    "zoom": 17, "accept-language": "en"})
    request = urllib.request.Request(
        f"https://nominatim.openstreetmap.org/reverse?{query}",
        headers={"User-Agent": "CSE466-waste-dumping-student-project/1.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response).get("display_name", "")


def suggest_place(lat, lon):
    try:
        return lookup_place(round(lat, 6), round(lon, 6))
    except (OSError, ValueError):
        st.info("Could not look up the place name. You can type it yourself.")
        return ""


@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def record_location(photo_id, gps):
    st.subheader("Record the location")
    lat = lon = None
    source = "place name only"
    if gps:
        lat, lon = gps
        source = "photo GPS"
        st.write(f"GPS from the photo: {lat:.6f}, {lon:.6f}")
    else:
        st.write("This photo has no GPS. Enter coordinates only if you really know them.")
        lat = st.number_input("Latitude", -90.0, 90.0, None, format="%.6f", key=f"lat_{photo_id}")
        lon = st.number_input("Longitude", -180.0, 180.0, None, format="%.6f", key=f"lon_{photo_id}")
        if lat is not None and lon is not None:
            source = "entered by user"

    suggestion = suggest_place(lat, lon) if lat is not None and lon is not None else ""
    place = st.text_input("Place name (you can correct it)", value=suggestion,
                          key=f"place_{photo_id}_{lat}_{lon}")
    st.caption("Coordinates are sent to OpenStreetMap to find the name. "
               "Place data © OpenStreetMap contributors.")

    saved = st.session_state.setdefault("saved", set())
    if photo_id in saved:
        st.success("Report saved.")
    elif st.button("Confirm and save report", key=f"save_{photo_id}"):
        has_coords = lat is not None and lon is not None
        if not has_coords and not place.strip():
            st.error("Enter a place name or both coordinates.")
            return
        save_report({
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "status": ILLEGAL,
            "latitude": lat if has_coords else "",
            "longitude": lon if has_coords else "",
            "location_source": source,
            "place_name": place.strip(),
        })
        saved.add(photo_id)
        st.success("Report saved.")


def show_reports():
    if not REPORTS.exists():
        return
    reports = pd.read_csv(REPORTS)
    st.subheader("Saved reports")
    st.dataframe(reports)
    points = reports.dropna(subset=["latitude", "longitude"]).copy()
    if points.empty:
        return
    points["place_name"] = points["place_name"].fillna("No place name entered")
    dots = pdk.Layer("ScatterplotLayer", data=points, get_position="[longitude, latitude]",
                     get_radius=5, radius_min_pixels=6, get_fill_color=[220, 40, 60],
                     pickable=True)
    view = pdk.ViewState(latitude=points["latitude"].mean(),
                         longitude=points["longitude"].mean(), zoom=15)
    st.pydeck_chart(pdk.Deck(layers=[dots], initial_view_state=view, map_style=None,
                             tooltip={"text": "{place_name}\n{status}\n{saved_at}"}))
    st.caption("Hover over a dot to see its details.")


def main():
    st.title("Illegal Waste Dumping Detector")
    st.caption("A student prototype. The model often misses objects, so check every result.")
    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        return

    upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "heic"])
    if upload:
        photo_id = hashlib.sha256(upload.getvalue()).hexdigest()[:12]
        original = Image.open(upload)
        gps = read_gps(original)
        image = ImageOps.exif_transpose(original).convert("RGB")

        result = load_model().predict(image, conf=CONF, iou=IOU, imgsz=640, verbose=False)[0]
        st.image(result.plot()[..., ::-1])

        boxes = {"bin": [], "garbage_pile": []}
        for cls, box in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist()):
            boxes[result.names[int(cls)]].append(box)
        piles, bins = boxes["garbage_pile"], boxes["bin"]
        status = judge(piles, bins)

        if not piles and st.checkbox("There is a garbage pile the model missed", key=f"miss_{photo_id}"):
            status = ASK

        if status == ASK:
            answer = st.radio("Is there a bin right beside the garbage pile?",
                              ["Yes", "No"], index=None, key=f"bin_{photo_id}")
            if answer:
                status = PARTIAL if answer == "Yes" else ILLEGAL

        if status != ASK:
            st.header(f"Result: {status}")
        if status == ILLEGAL:
            record_location(photo_id, gps)

    show_reports()


if __name__ == "__main__":
    main()
