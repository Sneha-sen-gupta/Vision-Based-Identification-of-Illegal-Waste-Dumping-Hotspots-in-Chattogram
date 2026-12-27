# Vision-Based Identification of Illegal Waste Dumping Hotspots in Chattogram

## Project Overview

This project aims to identify suspected illegal waste dumping in Chattogram using Machine Learning and Computer Vision. A YOLOv8 model detects garbage piles and bins in an uploaded photo, and a project rule decides whether the case is legal, partially legal or suspected illegal. Confirmed suspected cases are saved with their location and shown on a map.

This is a student prototype. The model often misses objects, so every result needs human checking.

## Features

- Detect garbage piles and bins from an uploaded photo.
- Ask the user whether a bin is beside a pile when none is detected.
- Classify each case using a project rule (see below).
- Read GPS from the photo, or accept a location from the user.
- Suggest a place name using OpenStreetMap.
- Require the user's confirmation before saving a report.
- Show reports with coordinates on a map to help spot recurring locations.

| Case | Result |
|---|---|
| Bin detected, no garbage pile | Legal |
| Pile beside a bin (detected, or confirmed by the user) | Partially legal |
| Pile with no bin beside it | Suspected illegal |

This rule is a project assumption, not a legal decision.

## Technologies

- Python
- Google Colab
- Roboflow
- Ultralytics YOLOv8
- Streamlit
- OpenStreetMap (Nominatim)

## Dataset and Results

240 photos were collected in Chattogram, and 113 were annotated (139 garbage pile and 44 bin boxes). Photos were split by scene into 79 training, 17 validation and 17 test images.

| Test result | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| All classes | 0.50 | 0.43 | 0.36 | 0.17 |

At the app's confidence setting of 0.5, the model found 5 of 25 test objects, with 5 false detections.

## Limitations

- The dataset is small, with many photos of the same scenes.
- No verified list of official collection points was used.
- GPS positions and place names are approximate.
- The proposal and flowchart show the original plan. Official collection points are no longer a detection class.

## How to Run

```powershell
pip install ultralytics streamlit pillow pillow-heif pandas
streamlit run app/streamlit_app.py
```

The trained model must be at `models/longer/weights/best.pt`.

## Team Details

| Name            | Student ID |
| --------------- | ---------- |
| Sneha Sen Gupta | 233019612  |
| Antara Fairuz   | 233015012  |
| Humana Ali      | 233020012  |

## Course Details

- **Course Code:** CSE 466
- **Course Name:** Python-Based Project Development
- **Instructor:** Sourav Adhikary

## Project Documents

- [Project Proposal](PythonProjectProposal.pdf)
- [Proposed Flowchart](Proposed_Flowchart.jpeg)
