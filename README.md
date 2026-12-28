# Vision-Based Identification of Illegal Waste Dumping Hotspots in Chattogram

CSE 466 (Python-Based Project Development), East Delta University.

A student prototype that detects garbage piles and bins in a photo, applies a simple project rule, and records suspected dumping locations on a map. It is a proof of concept, not a reliable detector.

## How it works

1. A YOLOv8n model detects `garbage_pile` and `bin`.
2. A rule decides the status of the photo (below).
3. For suspected illegal dumping, the app takes the location from the photo's GPS or from the user, looks up a place name on OpenStreetMap, and saves a report after the user confirms it.

| Photo shows | Status |
|---|---|
| A bin and no garbage pile | Legal |
| Every pile is beside a detected bin | Partially legal |
| A pile with no detected bin, user says a bin is beside it | Partially legal |
| A pile with no detected bin, user says there is none | Suspected illegal |
| Nothing detected | No garbage pile or bin detected |

"Beside" means the gap between the boxes is within 15% of the bin's width and height. These labels are a project assumption, not a legal finding.

## Dataset

- 231 annotated images in the current dataset: 197 training, 17 validation and 17 test images.
- The dataset contains two object classes: `bin` and `garbage_pile`.
- Across the three splits, the reported annotations total 359 object instances: 155 `bin` instances and 204 `garbage_pile` instances.
- Training split: 314 instances (141 `bin`, 173 `garbage_pile`).
- Validation split: 28 instances (8 `bin`, 20 `garbage_pile`).
- Test split: 17 instances (6 `bin`, 11 `garbage_pile`).
- The dataset also contains 20 training images and 3 validation images recorded as backgrounds (images without labelled objects).
- Photos, location data and model weights are not included in this repository.

## Split

The current dataset was evaluated using the following split:

| Split | Images | `bin` boxes | `garbage_pile` boxes | Total boxes |
|---|---:|---:|---:|---:|
| Train | 197 | 141 | 173 | 314 |
| Validation | 17 | 8 | 20 | 28 |
| Test | 17 | 6 | 11 | 17 |
| **Total** | **231** | **155** | **204** | **359** |

## Training

YOLOv8n with pretrained weights (Ultralytics 8.4.242), Google Colab T4 GPU, image size 640, batch 16, seed 42, up to 300 epochs with early stopping (patience 50). A 100-epoch baseline was trained first. The old and new model runs use the same YOLOv8n architecture (73 layers, 3,132,950 parameters and 8.6 GFLOPs); the results below compare their reported evaluation metrics.

## Results

The table reports object-detection metrics from Ultralytics. Precision and recall are not the same as simple image-classification accuracy. mAP@50 and mAP@50-95 are the main detection summary metrics.

| Set | Model | Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---:|---:|---:|---:|
| Train | Old | All | 69.8% | 55.6% | 42.3% | 26.2% |
| Train | New | All | 98.1% | 97.6% | 97.0% | 78.6% |
| Validation | Old | All | 82.8% | 55.0% | 64.5% | 39.6% |
| Validation | New | All | 80.7% | 68.1% | 71.6% | 47.8% |
| Test | Old | All | 73.6% | 26.5% | 18.9% | 8.46% |
| Test | New | All | 66.7% | 39.4% | 31.0% | 11.6% |
| Test | New | `bin` | 50.0% | 33.3% | 22.4% | 10.1% |
| Test | New | `garbage_pile` | 83.3% | 45.5% | 39.6% | 13.1% |

The new model's image-level exact-match accuracy, calculated separately from the detection metrics, was 9 of 17 test images (52.94%). The old model achieved 8 of 17 (47.06%). This image-level measure counts an image as correct only when its predicted image-level result exactly matches the expected result; it should not be confused with mAP.

The app uses confidence 0.5 and overlap (IoU) 0.5. The test-set results show that the new model improved recall and mAP compared with the old model, but its precision was slightly lower. Its test mAP@50 was 31.0%, so the training result of 97.0% should not be presented as its expected performance on unseen photos.

## Limitations

- The dataset is still small: 231 images, including only 17 test images. Results can change substantially with a small number of additional images.
- The new model's training metrics are much higher than its test metrics (97.0% versus 31.0% mAP@50), which indicates a substantial generalization gap and possible overfitting.
- On the test set, the new model achieved 39.4% recall overall, so it still misses many labelled objects. "No detection" does not mean there is no dumping.
- Test performance differs by class. The new model achieved 22.4% mAP@50 for `bin` and 39.6% for `garbage_pile`.
- The image-level exact-match test accuracy is 52.94% (9 of 17 images); this is a separate measure from object-detection mAP.
- Some drain photos have small boxes around separate items, which may be inconsistent with the annotation guidelines.
- Scene grouping and annotation consistency may affect the reliability of the evaluation.
- A bin in a photo does not prove a site is official. No verified list of official collection points was used.
- A 2D photo cannot show depth, so a distant bin may appear to be beside a pile.
- GPS positions and looked-up place names are approximate.

The original plan had a third class, `collection_point`. It was dropped because official status could not be judged from a photo.

## Future work

Collect photos from many more sites, review label consistency, add a verified collection point list, and evaluate on a larger independent test set. Improve annotation consistency and investigate the gap between training and test performance.

## Running the app

```powershell
pip install ultralytics streamlit pillow pillow-heif pandas
streamlit run app/streamlit_app.py
```

The trained model must be at `models/longer/weights/best.pt`. Coordinates are sent to OpenStreetMap for the place name lookup. Place data © OpenStreetMap contributors.

See `docs/annotation_guidelines.md` for the labelling rules.
## Project Flowchart

The following flowchart illustrates the proposed workflow of the project.

![Proposed Project Flowchart](Proposed_Flowchart.jpeg)

## Project Proposal

You can view or download the original project proposal below:

[**Download Python Project Proposal (PDF)**](PythonProjectProposal.pdf)