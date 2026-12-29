"""Chattogram Waste Watch — AI waste detection and hotspot monitoring."""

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
FIELDS = [
    "saved_at",
    "status",
    "latitude",
    "longitude",
    "location_source",
    "place_name",
]

CONF, IOU = 0.5, 0.5

register_heif_opener()

st.set_page_config(
    page_title="Chattogram Waste Watch",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------- DESIGN --------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

/* GLOBAL FONT */

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* MAIN APPLICATION - THEME RESPONSIVE */

.stApp {
    background-color: var(--background-color);
    color: var(--text-color);
}

/* MAIN HEADER */

header[data-testid="stHeader"] {
    background: transparent;
}

/* MAIN CONTENT CONTAINER */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR - SAME DARK DESIGN IN BOTH THEMES */

section[data-testid="stSidebar"] {
    background: #102B35 !important;
}

section[data-testid="stSidebar"] * {
    color: #F2F8F7 !important;
}

/* HERO SECTION - SAME GRADIENT IN BOTH THEMES */

.hero {
    background: linear-gradient(120deg, #102F3A, #176B68);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #D7EBE8 !important;
    font-size: 15px;
    margin-bottom: 0;
}

/* SECTION TITLES - THEME RESPONSIVE */

.section-title {
    color: var(--text-color);
    font-size: 23px;
    font-weight: 800;
    margin: 25px 0 14px 0;
}

/* STAT CARDS - THEME RESPONSIVE */

.stat-card {
    background: var(--secondary-background-color);
    color: var(--text-color);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid var(--secondary-background-color);
    box-shadow: 0 3px 12px rgba(20, 50, 60, 0.04);
    min-height: 120px;
}

.stat-label {
    color: var(--text-color);
    opacity: 0.7;
    font-size: 13px;
    font-weight: 600;
}

.stat-value {
    color: var(--text-color);
    font-size: 30px;
    font-weight: 800;
    margin-top: 9px;
}

/* INFORMATION CARDS - THEME RESPONSIVE */

.info-card {
    background: var(--secondary-background-color);
    color: var(--text-color);
    border: 1px solid var(--secondary-background-color);
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

.info-card h3,
.info-card p {
    color: var(--text-color);
}

/* FILE UPLOADER - THEME RESPONSIVE */

div[data-testid="stFileUploader"] {
    background: var(--secondary-background-color);
    color: var(--text-color);
    border: 2px dashed #8ABBB4;
    border-radius: 16px;
    padding: 15px;
}

/* UPLOADER TEXT */

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small {
    color: var(--text-color);
}

/* BUTTONS */

.stButton > button {
    background: #167C72;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 9px 18px;
}

.stButton > button:hover {
    background: #105E57;
    color: white;
    border: none;
}

/* DATAFRAME */

div[data-testid="stDataFrame"] {
    border: 1px solid var(--secondary-background-color);
    border-radius: 12px;
}

/* INPUTS AND SELECT BOXES */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    color: var(--text-color);
}

/* HIDE STREAMLIT FOOTER */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# -------------------- EXISTING FUNCTIONS --------------------

def read_gps(image):
    """Extract valid GPS coordinates from photo metadata."""
    try:
        gps = image.getexif().get_ifd(0x8825)

        def degrees(value, ref):
            d, m, s = (float(v) for v in value)
            result = d + m / 60 + s / 3600
            return -result if ref in ("S", "W") else result

        lat = degrees(gps[2], gps[1])
        lon = degrees(gps[4], gps[3])

    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None

    valid = (
        -90 <= lat <= 90
        and -180 <= lon <= 180
        and (lat, lon) != (0, 0)
    )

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
    query = urllib.parse.urlencode({
        "format": "jsonv2",
        "lat": lat,
        "lon": lon,
        "zoom": 17,
        "accept-language": "en",
    })

    request = urllib.request.Request(
        f"https://nominatim.openstreetmap.org/reverse?{query}",
        headers={
            "User-Agent": "CSE466-waste-dumping-student-project/1.0"
        },
    )

    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response).get("display_name", "")


def suggest_place(lat, lon):
    try:
        return lookup_place(round(lat, 6), round(lon, 6))
    except (OSError, ValueError):
        st.info("Could not look up the place name. You can enter it manually.")
        return ""


@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


# -------------------- LOCATION AND REPORTS --------------------

def record_location(photo_id, gps):
    st.markdown(
        '<div class="section-title">📍 Record Location</div>',
        unsafe_allow_html=True,
    )

    lat = lon = None
    source = "place name only"

    if gps:
        lat, lon = gps
        source = "photo GPS"
        st.success(f"GPS coordinates found: {lat:.6f}, {lon:.6f}")

    else:
        st.info(
            "This photo has no GPS information. "
            "Enter coordinates only if known."
        )

        c1, c2 = st.columns(2)

        with c1:
            lat = st.number_input(
                "Latitude",
                -90.0,
                90.0,
                None,
                format="%.6f",
                key=f"lat_{photo_id}",
            )

        with c2:
            lon = st.number_input(
                "Longitude",
                -180.0,
                180.0,
                None,
                format="%.6f",
                key=f"lon_{photo_id}",
            )

        if lat is not None and lon is not None:
            source = "entered by user"

    suggestion = (
        suggest_place(lat, lon)
        if lat is not None and lon is not None
        else ""
    )

    place = st.text_input(
        "Place name",
        value=suggestion,
        key=f"place_{photo_id}_{lat}_{lon}",
        placeholder="Enter the location or nearby landmark",
    )

    st.caption("Location lookup uses OpenStreetMap.")

    saved = st.session_state.setdefault("saved", set())

    if photo_id in saved:
        st.success("Report saved successfully.")

    elif st.button("Save Report", key=f"save_{photo_id}"):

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
        st.success("Report saved successfully!")
        st.rerun()


def read_reports():
    if not REPORTS.exists():
        return pd.DataFrame(columns=FIELDS)

    try:
        reports = pd.read_csv(REPORTS)

        for field in FIELDS:
            if field not in reports.columns:
                reports[field] = ""

        return reports[FIELDS].fillna("")

    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=FIELDS)


def show_map(reports):
    points = reports.copy()

    points["latitude"] = pd.to_numeric(
        points["latitude"], errors="coerce"
    )
    points["longitude"] = pd.to_numeric(
        points["longitude"], errors="coerce"
    )

    points = points.dropna(subset=["latitude", "longitude"])

    if points.empty:
        st.info("No GPS-tagged reports are available for the map yet.")
        return

    st.markdown(
        '<div class="section-title">🗺️ Reported Hotspots</div>',
        unsafe_allow_html=True,
    )

    points["place_name"] = points["place_name"].replace(
        "", "Location not named"
    )

    dots = pdk.Layer(
        "ScatterplotLayer",
        data=points,
        get_position="[longitude, latitude]",
        get_radius=5,
        radius_min_pixels=7,
        get_fill_color=[22, 124, 114],
        pickable=True,
    )

    view = pdk.ViewState(
        latitude=points["latitude"].mean(),
        longitude=points["longitude"].mean(),
        zoom=12,
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=[dots],
            initial_view_state=view,
            map_style=None,
            tooltip={"text": "{place_name}\n{status}\n{saved_at}"},
        ),
        use_container_width=True,
    )


def delete_report(index):
    reports = read_reports()
    reports = reports.drop(index=index).reset_index(drop=True)

    REPORTS.parent.mkdir(parents=True, exist_ok=True)
    reports.to_csv(REPORTS, index=False)


def show_reports():
    st.markdown(
        '<div class="hero"><h1>Report Management</h1>'
        '<p>Review and manage saved waste-dumping reports.</p></div>',
        unsafe_allow_html=True,
    )

    reports = read_reports()

    if reports.empty:
        st.info("There are currently no saved reports.")
        return

    st.markdown(
        '<div class="section-title">📋 Saved Reports</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        reports,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        '<div class="section-title">🗑️ Manage Reports</div>',
        unsafe_allow_html=True,
    )

    labels = {}

    for i, row in reports.iterrows():
        place = str(row["place_name"]).strip() or "Unnamed location"
        date = str(row["saved_at"])
        labels[f"Report {i + 1} — {place} — {date}"] = i

    selected = st.selectbox(
        "Select a report to delete",
        list(labels.keys()),
        key="delete_report_select",
    )

    if st.button("Delete Selected Report", key="delete_one"):
        delete_report(labels[selected])
        st.success("Selected report deleted.")
        st.rerun()

    st.divider()

    if "confirm_clear" not in st.session_state:
        st.session_state.confirm_clear = False

    if not st.session_state.confirm_clear:

        if st.button("Clear All Reports", key="clear_all"):
            st.session_state.confirm_clear = True
            st.rerun()

    else:
        st.warning(
            "Are you sure? This will permanently delete all saved reports."
        )

        c1, c2 = st.columns(2)

        with c1:
            if st.button("Yes, Delete All", key="confirm_delete_all"):
                REPORTS.parent.mkdir(parents=True, exist_ok=True)

                pd.DataFrame(columns=FIELDS).to_csv(
                    REPORTS, index=False
                )

                st.session_state.confirm_clear = False
                st.session_state.saved = set()

                st.success("All reports have been deleted.")
                st.rerun()

        with c2:
            if st.button("Cancel", key="cancel_delete_all"):
                st.session_state.confirm_clear = False
                st.rerun()

    show_map(reports)


# -------------------- DASHBOARD --------------------

def show_dashboard():
    reports = read_reports()

    gps_reports = reports.copy()

    if not gps_reports.empty:
        gps_reports["latitude"] = pd.to_numeric(
            gps_reports["latitude"], errors="coerce"
        )

        gps_reports["longitude"] = pd.to_numeric(
            gps_reports["longitude"], errors="coerce"
        )

        gps_count = len(
            gps_reports.dropna(subset=["latitude", "longitude"])
        )

        named_count = (
            gps_reports["place_name"].astype(str).str.strip()
            .ne("").sum()
        )

    else:
        gps_count = 0
        named_count = 0

    st.markdown("""
    <div class="hero">
        <h1>🌿 Chattogram Waste Watch</h1>
        <p>AI-powered waste detection and illegal dumping hotspot monitoring.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    stats = [
        ("TOTAL SAVED REPORTS", len(reports), "📋"),
        ("GPS-TAGGED REPORTS", gps_count, "📍"),
        ("NAMED LOCATIONS", named_count, "🏙️"),
    ]

    for col, (label, value, emoji) in zip([c1, c2, c3], stats):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{emoji} {label}</div>
                <div class="stat-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Welcome</div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    <div class="info-card">
        <h3>♻️ Monitor Waste. Identify Problems. Support Cleaner Communities.</h3>
        <p>
        Upload a photograph to identify visible garbage piles and bins.
        Review the result, record a location when appropriate, and manage
        your saved reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

    show_map(reports)


# -------------------- DETECTION --------------------

def show_detection():
    st.markdown("""
    <div class="hero">
        <h1>🔍 Waste Detection</h1>
        <p>Upload a photograph to inspect visible bins and garbage piles.</p>
    </div>
    """, unsafe_allow_html=True)

    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        return

    upload = st.file_uploader(
        "Upload your photograph",
        type=["jpg", "jpeg", "png", "heic"],
    )

    if not upload:
        st.markdown("""
        <div class="info-card">
            <h3>📷 Ready to inspect?</h3>
            <p>Choose a JPG, JPEG, PNG, or HEIC photograph to begin.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    photo_id = hashlib.sha256(upload.getvalue()).hexdigest()[:12]

    original = Image.open(upload)
    gps = read_gps(original)
    image = ImageOps.exif_transpose(original).convert("RGB")

    st.markdown(
        '<div class="section-title">Uploaded Photograph</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Analyzing photograph..."):
        result = load_model().predict(
            image,
            conf=CONF,
            iou=IOU,
            imgsz=640,
            verbose=False,
        )[0]

    st.image(
        result.plot()[..., ::-1],
        caption="Detection results",
        use_container_width=True,
    )

    boxes = {"bin": [], "garbage_pile": []}

    for cls, box in zip(
        result.boxes.cls.tolist(),
        result.boxes.xyxy.tolist(),
    ):
        class_name = result.names[int(cls)]

        if class_name in boxes:
            boxes[class_name].append(box)

    piles = boxes["garbage_pile"]
    bins = boxes["bin"]

    st.markdown(
        '<div class="section-title">Detection Summary</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">🗑️ GARBAGE PILES DETECTED</div>
            <div class="stat-value">{len(piles)}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">♻️ BINS DETECTED</div>
            <div class="stat-value">{len(bins)}</div>
        </div>
        """, unsafe_allow_html=True)

    status = judge(piles, bins)

    if not piles and st.checkbox(
        "There is a garbage pile the model missed",
        key=f"miss_{photo_id}",
    ):
        status = ASK

    if status == ASK:
        st.info(
            "Please review the photograph and provide additional information."
        )

        answer = st.radio(
            "Is there a bin right beside the garbage pile?",
            ["Yes", "No"],
            index=None,
            key=f"bin_{photo_id}",
        )

        if answer:
            status = PARTIAL if answer == "Yes" else ILLEGAL

    if status != ASK:
        st.markdown(
            '<div class="section-title">Assessment Result</div>',
            unsafe_allow_html=True,
        )

        if status == ILLEGAL:
            st.error(f"Result: {status}")

            st.caption(
                "This is a project-rule assessment, not official municipal "
                "verification of dumping legality."
            )

            record_location(photo_id, gps)

        elif status == PARTIAL:
            st.warning(f"Result: {status}")

        else:
            st.success(f"Result: {status}")


# -------------------- MAIN APPLICATION --------------------

def main():
    with st.sidebar:
        st.markdown("# 🌿 Waste Watch")
        st.caption("Chattogram Environmental Monitoring")

        st.divider()

        page = st.radio(
            "NAVIGATION",
            ["Dashboard", "Waste Detection", "Report History"],
            label_visibility="visible",
        )

    if page == "Dashboard":
        show_dashboard()

    elif page == "Waste Detection":
        show_detection()

    elif page == "Report History":
        show_reports()


if __name__ == "__main__":
    main()