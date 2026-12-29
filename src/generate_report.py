"""Build reports/ML_project_report.pdf from the project's real data, model and training logs.

Run from the project folder:  python src/generate_report.py
Optional: put app screenshots (png/jpg) in reports/screenshots to include them.
"""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image as PILImage
from PIL import ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "dataset_split"
LOCATIONS = ROOT / "data" / "processed" / "combined_location_dataset.csv"
MODEL = ROOT / "models" / "longer" / "weights" / "best.pt"
WORK = ROOT / "reports" / "report_assets"
OUTPUT = ROOT / "reports" / "ML_project_report.pdf"
SHOTS = ROOT / "reports" / "screenshots"
NAMES = ["bin", "garbage_pile"]
SPLITS = ["train", "val", "test"]
CONF, IOU = 0.5, 0.5

STYLES = getSampleStyleSheet()
STYLES["BodyText"].leading = 14


def P(text, style="BodyText"):
    return Paragraph(text, STYLES[style])


def bullets(items):
    return [Paragraph(t, STYLES["BodyText"], bulletText="•") for t in items]


def table(rows, widths=None, size=8.5):
    cell = STYLES["BodyText"].clone("cell", fontSize=size, leading=size + 2.5)
    data = [[Paragraph(f"<b>{v}</b>" if i == 0 else str(v), cell) for v in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def picture(path, max_w=16 * cm, max_h=11 * cm):
    w, h = PILImage.open(path).size
    scale = min(max_w / w, max_h / h)
    return Image(str(path), w * scale, h * scale)


def figure(path, caption, **size):
    return KeepTogether([picture(path, **size), P(f"<i>{caption}</i>"), Spacer(1, 8)])


def savefig(name):
    path = WORK / name
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def read_boxes(image_path):
    """Return [(class, x, y, w, h)] with normalised values."""
    label = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
    rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
    return [(int(r[0]), *map(float, r[1:5])) for r in rows]


def corners(box):
    c, x, y, w, h = box
    return c, x - w / 2, y - h / 2, x + w / 2, y + h / 2


def overlap(a, b):
    w = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - w * h
    return w * h / union if union else 0


def draw(image_path, boxes, out_name):
    """Save a copy of the image with boxes (class, x1, y1, x2, y2; normalised)."""
    image = PILImage.open(image_path).convert("RGB")
    pen = ImageDraw.Draw(image)
    width = max(3, image.width // 250)
    for c, x1, y1, x2, y2 in boxes:
        colour = (150, 0, 200) if c == 0 else (255, 60, 60)
        pen.rectangle([x1 * image.width, y1 * image.height, x2 * image.width,
                       y2 * image.height], outline=colour, width=width)
    image.thumbnail((900, 900))
    path = WORK / out_name
    image.save(path, quality=90)
    return path


def confusion(model, images):
    """3x3 matrix at the app settings: rows actual, columns predicted, last = background."""
    matrix = [[0] * 3 for _ in range(3)]
    examples = []
    for path in images:
        truth = [corners(b) for b in read_boxes(path)]
        result = model.predict(str(path), conf=CONF, iou=IOU, imgsz=640, verbose=False)[0]
        preds = [corners((int(c), *b)) for c, b in
                 zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())]
        examples.append((path, truth, preds))
        left, unmatched = list(truth), []
        for p in preds:  # first pass: same class
            found = [t for t in left if t[0] == p[0] and overlap(t, p) >= 0.5]
            if found:
                left.remove(max(found, key=lambda t: overlap(t, p)))
                matrix[p[0]][p[0]] += 1
            else:
                unmatched.append(p)
        for p in unmatched:  # second pass: wrong class, otherwise false alarm
            found = [t for t in left if overlap(t, p) >= 0.5]
            if found:
                t = max(found, key=lambda t: overlap(t, p))
                left.remove(t)
                matrix[t[0]][p[0]] += 1
            else:
                matrix[2][p[0]] += 1
        for t in left:
            matrix[t[0]][2] += 1
    return matrix, examples


def scores(matrix, classes):
    tp = sum(matrix[c][c] for c in classes)
    fp = sum(matrix[r][c] for c in classes for r in range(3) if r != c)
    fn = sum(matrix[c][k] for c in classes for k in range(3) if k != c)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    accuracy = tp / (tp + fp + fn) if tp + fp + fn else 0
    return tp, fp, fn, accuracy, precision, recall, f1


def plot_pipeline():
    steps = ["Photo collection (240 photos, Chattogram)", "Location metadata and HEIC to JPG",
             "Visual review and scene grouping", "Selection and privacy pixelation",
             "Bounding box annotation (Roboflow)", "Scene-based train / val / test split",
             "Transfer learning with YOLOv8n (Colab GPU)", "Validation: choose thresholds",
             "One-time test evaluation", "Streamlit app: detection, rule, report, map"]
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for i, step in enumerate(steps):
        y = len(steps) - i - 0.8
        ax.add_patch(FancyBboxPatch((0.08, y), 0.84, 0.5, boxstyle="round,pad=0.02",
                                    fc="#dce6f2", ec="#2f5597"))
        ax.text(0.5, y + 0.25, step, ha="center", va="center", fontsize=10)
        if i < len(steps) - 1:
            ax.annotate("", (0.5, y - 0.48), (0.5, y - 0.02), arrowprops={"arrowstyle": "->"})
    return savefig("pipeline.png")


def main():
    for needed in (DATA / "data.yaml", MODEL):
        if not needed.exists():
            raise SystemExit(f"Missing: {needed}")
    WORK.mkdir(parents=True, exist_ok=True)

    images = {s: sorted((DATA / s / "images").glob("*.jpg")) for s in SPLITS}
    counts = {s: [0, 0, 0] for s in SPLITS}  # bin, pile, background images
    for s in SPLITS:
        for path in images[s]:
            boxes = read_boxes(path)
            counts[s][2] += not boxes
            for b in boxes:
                counts[s][b[0]] += 1
    total_images = sum(len(v) for v in images.values())
    total = [sum(counts[s][i] for s in SPLITS) for i in range(3)]

    model = YOLO(str(MODEL))
    metrics = {}
    for split in ["val", "test"]:
        metrics[split] = model.val(data=str(DATA / "data.yaml"), split=split, imgsz=640,
                                   batch=8, workers=0, plots=True, project=str(WORK),
                                   name=f"eval_{split}", exist_ok=True)
    matrix, examples = confusion(model, images["test"])

    # ---------- graphs ----------
    pd.DataFrame({"bin": [counts[s][0] for s in SPLITS],
                  "garbage_pile": [counts[s][1] for s in SPLITS]}, index=SPLITS
                 ).plot.bar(figsize=(7, 3.5), rot=0, title="Annotated boxes per split")
    class_plot = savefig("classes.png")

    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(matrix, cmap="Blues")
    labels = NAMES + ["background"]
    ax.set_xticks(range(3), labels, rotation=20)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test confusion matrix (conf {CONF}, IoU match 0.5)", fontsize=10)
    top = max(max(row) for row in matrix) or 1
    for r in range(3):
        for c in range(3):
            text = "-" if r == c == 2 else str(matrix[r][c])
            ax.text(c, r, text, ha="center", va="center",
                    color="white" if matrix[r][c] > top / 2 else "black")
    matrix_plot = savefig("confusion.png")

    curve_plot, epochs_text = None, ""
    log = MODEL.parent.parent / "results.csv"
    if log.exists():
        run = pd.read_csv(log)
        run.columns = run.columns.str.strip()
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for col in ["train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"]:
            axes[0].plot(run["epoch"], run[col], label=col)
        for col in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                    "metrics/mAP50-95(B)"]:
            axes[1].plot(run["epoch"], run[col], label=col.split("/")[1])
        axes[0].set_title("Loss")
        axes[0].set_ylim(0, 8)
        axes[1].set_title("Validation metrics")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.legend(fontsize=7)
        curve_plot = savefig("training.png")
        epochs_text = f" Training ran for {len(run)} epochs."

    comparison = {s: [metrics[s].box.mp, metrics[s].box.mr, metrics[s].box.map50,
                      metrics[s].box.map] for s in ["val", "test"]}
    pd.DataFrame(comparison, index=["Precision", "Recall", "mAP@50", "mAP@50-95"]
                 ).plot.bar(figsize=(7, 3.5), rot=0, ylim=(0, 1), title="Validation vs test")
    compare_plot = savefig("compare.png")

    # ---------- tables ----------
    def standard_rows():
        rows = [["Set", "Class", "Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]]
        for split in ["val", "test"]:
            box = metrics[split].box
            entries = [("All", (box.mp, box.mr, box.map50, box.map))]
            entries += [(NAMES[int(c)], box.class_result(i))
                        for i, c in enumerate(box.ap_class_index)]
            for name, (p, r, a50, a) in entries:
                f1 = 2 * p * r / (p + r) if p + r else 0
                rows.append([split, name] + [f"{v:.2f}" for v in (p, r, f1, a50, a)])
        return rows

    app_rows = [["Class", "TP", "FP", "FN", "Accuracy*", "Precision", "Recall", "F1"]]
    for name, classes in [("bin", [0]), ("garbage_pile", [1]), ("All", [0, 1])]:
        tp, fp, fn, *values = scores(matrix, classes)
        app_rows.append([name, tp, fp, fn] + [f"{v:.2f}" for v in values])
    tp, fp, fn, accuracy, precision, recall, f1 = scores(matrix, [0, 1])

    samples = [["Image file", "Split", "Class", "x_center", "y_center", "width", "height"]]
    for s in SPLITS:
        chosen = [p for p in images[s] if read_boxes(p)][:3]
        for path in chosen:
            c, *v = read_boxes(path)[0]
            samples.append([path.name.split(".rf.")[0], s, NAMES[c]] + [f"{x:.3f}" for x in v])

    location_note = ""
    if LOCATIONS.exists():
        with LOCATIONS.open(encoding="utf-8-sig", newline="") as f:
            columns = next(csv.reader(f))
        location_note = (f" A separate location table has {len(columns)} columns. It is used to "
                         "describe where photos were taken, not to train the model.")

    # ---------- document ----------
    s = [Spacer(1, 4 * cm),
         P("Vision-Based Identification of Illegal Waste Dumping Hotspots in Chattogram", "Title"),
         P("CSE 466: Python-Based Project Development, East Delta University", "Heading3"),
         P("Instructor: Sourav Adhikary", "Heading3"), Spacer(1, 1 * cm),
         table([["Name", "Student ID"], ["Sneha Sen Gupta", "233019612"],
                ["Antara Fairuz", "233015012"], ["Humana Ali", "233020012"]],
               [8 * cm, 5 * cm], 10), PageBreak()]

    s += [P("1. Problem Statement", "Heading1"),
          P("Waste is often left on roadsides, in drains and in canals in Chattogram. Finding these "
            "places by manual inspection is slow. This project tests whether a photo can be used to "
            "locate garbage piles and bins automatically, so that suspected illegal dumping can be "
            "recorded with its location and reviewed by a person."),
          P("2. Motivation and Objectives", "Heading1"),
          P("Dumped waste affects health, blocks drainage and spoils public space. A photo-based "
            "tool could let citizens report problem spots. The objectives were to:"),
          *bullets(["build an original image dataset from Chattogram;",
                    "train a model to detect garbage piles and bins;",
                    "evaluate it on scenes it had not seen;",
                    "apply a simple rule and map confirmed suspected cases."]),
          P("3. Why Machine Learning", "Heading1"),
          P("Waste has no fixed shape, colour or size, and photos vary in lighting, angle and "
            "background. Hand-written rules cannot describe this variety. A supervised deep learning "
            "detector learns visual patterns from labelled examples and also returns the position of "
            "each object, which the dumping rule needs.")]

    s += [P("4. Dataset", "Heading1"),
          P("<b>Data source:</b> photographs collected by the project team in Chattogram. The final model uses "
            "only these photos (experiments with extra images are in Sections 9.3 and 9.4). The pretrained starting weights come from "
            "Ultralytics (trained on the COCO dataset)."),
          table([["Item", "Count"], ["Photos collected (136 JPG, 104 HEIC)", 240],
                 ["Labelled images used (data instances)", total_images],
                 ["Annotated objects", total[0] + total[1]],
                 ["garbage_pile / bin boxes", f"{total[1]} / {total[0]}"],
                 ["Background images without objects", total[2]],
                 ["Input values per image (640 x 640 x 3 pixels)", "1,228,800"],
                 ["Output classes", 2]], [10 * cm, 5 * cm]),
          Spacer(1, 6),
          P("<b>Features:</b> the model has no hand-made tabular features. Its input is the pixel "
            "values of the image, and the network learns its own features such as edges, textures "
            "and shapes. <b>Target:</b> for every object, a class (bin = 0, garbage_pile = 1) and a "
            "bounding box (x_center, y_center, width, height), scaled from 0 to 1." + location_note),
          P("4.1 Sample records", "Heading2"), table(samples, size=7.5), Spacer(1, 8)]

    shown = []
    for s_name in SPLITS[:2]:
        for path in [p for p in images[s_name] if read_boxes(p)][::5][:2]:
            shown.append(draw(path, [corners(b) for b in read_boxes(path)],
                              f"sample_{len(shown)}.jpg"))
    if shown:
        cells = [picture(p, 7.8 * cm, 6 * cm) for p in shown]
        cells += [""] * (len(cells) % 2)
        s += [Table([cells[i:i + 2] for i in range(0, len(cells), 2)]),
              P("<i>Sample labelled images (red: garbage_pile, purple: bin).</i>")]
    s += [figure(class_plot, "Class distribution. The classes and splits are small and imbalanced.")]

    s += [P("5. ML Methodology and Workflow", "Heading1"),
          P("This is a supervised object detection task solved with transfer learning."),
          figure(plot_pipeline(), "Complete ML pipeline.", max_w=13 * cm, max_h=18 * cm),
          P("6. Data Preprocessing", "Heading1"),
          *bullets([
              "HEIC photos were converted to RGB JPEG copies, and EXIF metadata was removed.",
              "All images were checked for readability, format and dimensions.",
              "Similar photos were grouped into 53 scenes by visual review.",
              "Faces, number plates and phone numbers were pixelated by hand where identified.",
              "Roboflow applied auto-orientation and resizing to fit within 1280 x 1280.",
              "During training images were resized to 640 (letterboxed) and scaled to 0-1.",
              "Training augmentation: mosaic, horizontal flip, HSV colour change, translation, "
              "scaling, random erasing and light blur or contrast changes. None was applied to "
              "validation or test images."])]

    s += [P("7. Model Selection", "Heading1"),
          P("<b>YOLOv8n</b> (You Only Look Once, nano) predicts all boxes and classes in one pass "
            "of a convolutional network. It has about 3 million parameters. It was chosen because "
            "the training set is very small, a smaller model has less capacity to overfit, the app "
            "must run on a CPU-only laptop, and pretrained weights allow transfer learning."),
          P("8. Training and Testing", "Heading1")]
    split_rows = [["Split", "Images", "bin", "garbage_pile", "Background images"]]
    split_rows += [[x, len(images[x]), counts[x][0], counts[x][1], counts[x][2]] for x in SPLITS]
    s += [table(split_rows), Spacer(1, 6),
          P("Each scene was placed in only one split to reduce data leakage. Training used a Google "
            "Colab Tesla T4 GPU, Ultralytics 8.4.242, batch size 16, image size 640, seed 42 and "
            "the AdamW optimizer chosen automatically. A 100-epoch baseline reached validation "
            "mAP@50 0.53. A second run allowed up to 300 epochs with early stopping (patience 50) "
            "and reached 0.59, so it was selected." + epochs_text +
            f" The confidence ({CONF}) and overlap ({IOU}) thresholds were chosen on validation. "
            "The test set was used for the final evaluation and not for tuning.")]
    if curve_plot:
        s += [figure(curve_plot, "Training curves of the selected model.")]

    s += [P("9. Experimental Results", "Heading1"),
          P("9.1 Standard detection metrics", "Heading2"), table(standard_rows()), Spacer(1, 6),
          figure(compare_plot, "Validation compared with test performance."),
          P("9.2 Results at the application threshold (test set)", "Heading2"), table(app_rows),
          P(f"<i>TP correct detections, FP false detections, FN missed objects. *Accuracy here is "
            "TP / (TP + FP + FN). Object detection has no countable true negatives, so ordinary "
            "classification accuracy is not defined. These F1 values are at confidence "
            f"{CONF}; Table 9.1 uses the threshold Ultralytics selects for its curves.</i>"),
          Spacer(1, 6),
          figure(matrix_plot, "Confusion matrix. The background row and column show false alarms "
                 "and missed objects.", max_w=11 * cm)]
    for curve in sorted((WORK / "eval_test").glob("*PR_curve.png")):
        s += [figure(curve, "Precision-recall curve on the test set.", max_w=13 * cm)]

    examples.sort(key=lambda e: -len(e[1]))
    for i, (path, truth, preds) in enumerate(examples[:3]):
        left = picture(draw(path, truth, f"truth_{i}.jpg"), 7.8 * cm, 7 * cm)
        right = picture(draw(path, preds, f"pred_{i}.jpg"), 7.8 * cm, 7 * cm)
        s += [KeepTogether([Table([[left, right]]),
                            P(f"<i>Test example {i + 1}: human labels (left) and model "
                              "predictions (right).</i>"), Spacer(1, 6)])]

    s += [P("9.3 Experiment: adding external training images", "Heading2"),
          P("33 selected pile photos from the public dataset Piles of garbage (naki, Roboflow "
            "Universe, CC BY 4.0) were added to the training set only (112 images). Settings and "
            "validation images were unchanged."),
          table([["Validation metric", "Own photos only", "With external photos"],
                 ["Precision", "0.82", "0.50"], ["Recall", "0.49", "0.45"],
                 ["mAP@50", "0.59", "0.49"], ["mAP@50-95", "0.34", "0.31"],
                 ["garbage_pile mAP@50-95", "0.21", "0.17"]]),
          P("Validation performance did not improve, so the original model was kept. A likely "
            "but untested reason is that the external photos differ from the local scenes. The "
            "external model was not evaluated on the test set.")]

    s += [P("9.4 Further experiments (validation set only)", "Heading2"),
          P("15 web images with bins and piles were labelled and added to the training set "
            "(94 images). YOLOv8n and the larger YOLOv8s were then trained. Validation and test "
            "images were unchanged."),
          table([["Model and training data", "Precision", "Recall", "mAP@50", "mAP@50-95",
                  "bin mAP@50-95", "pile mAP@50-95"],
                 ["YOLOv8n, own photos (selected)", "0.82", "0.49", "0.59", "0.34", "0.47", "0.21"],
                 ["YOLOv8n, plus 15 web images", "0.69", "0.55", "0.56", "0.41", "0.66", "0.16"],
                 ["YOLOv8s, plus 15 web images", "0.66", "0.53", "0.53", "0.37", "0.59", "0.15"]],
                size=7.5),
          P("Both new runs improved bin scores but lowered garbage pile scores. Because pile "
            "detection is central to the project, the original model was kept. With only 17 "
            "validation images these differences are uncertain, and repeated comparison on the "
            "same images can favour a model by chance. These runs were not evaluated on the "
            "test set.")]

    test_box = metrics["test"].box
    s += [P("10. Interpretation and Analysis", "Heading1"),
          P(f"At the application threshold the model found {tp} of {tp + fn} test objects and "
            f"made {fp} false detections (precision {precision:.2f}, recall {recall:.2f}, F1 "
            f"{f1:.2f}). The model is therefore <b>not reliable enough for real monitoring</b>. "
            "Missed objects are the main problem."),
          P(f"Test mAP@50 is {test_box.map50:.2f}, against {metrics['val'].box.map50:.2f} on "
            "validation. The gap suggests weak generalisation to new scenes, and some optimism in "
            "validation because it was used to select the run and thresholds. The stricter "
            f"mAP@50-95 ({test_box.map:.2f}) shows that box positions are often imprecise."),
          P("Likely causes, which were not separately tested, are the small number of varied "
            "scenes, unclear boundaries of garbage piles and some inconsistent labels. On "
            "validation images, parts of a truck were detected as bins and some spread-out waste "
            "was missed. With so few test objects, one detection changes recall noticeably."),
          P("11. Major Contributions", "Heading1"),
          *bullets(["An original, annotated set of street waste photos from Chattogram.",
                    "A scene-based split that reduces leakage between similar photos.",
                    "A manual privacy step before cloud annotation.",
                    "A working prototype joining detection, a rule, user confirmation and a map."]),
          P("12. Strengths and Weaknesses", "Heading1"),
          table([["Strengths", "Weaknesses"],
                 ["Real local data", "Very small dataset"],
                 ["Honest test on separate scenes", "Low recall"],
                 ["Small model that runs on a CPU", "Weak results for garbage_pile boxes"],
                 ["A person confirms reports", "Result depends partly on the user's answer"]],
                [8 * cm, 8 * cm]),
          P("13. Limitations", "Heading1"),
          *bullets(["Annotation and scene grouping were done by eye.",
                    "No verified list of official collection points was available, so the planned "
                    "collection_point class was dropped.",
                    "The rule (a pile beside a bin is partially legal, otherwise suspected "
                    "illegal) is a project assumption, not a legal standard.",
                    "A 2D photo cannot show depth or distance reliably.",
                    "GPS positions and looked-up place names are approximate."]),
          P("14. Improvements and Future Work", "Heading1"),
          *bullets(["Collect many more sites, times and lighting conditions.",
                    "Review labels with a second annotator.",
                    "Add background photos of trucks, walls and clean streets.",
                    "Try larger image sizes once more data is available.",
                    "Evaluate an improved model on a new, unseen test set.",
                    "Add verified collection points and a proper report database."]),
          P("15. Conclusion", "Heading1"),
          P("The project delivers a complete ML pipeline from data collection to a working "
            "application. Its detection performance is low, so it should be treated as a proof of "
            "concept with human verification.")]

    shots = sorted(p for p in SHOTS.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if shots:
        s += [P("Appendix: Application Screenshots", "Heading1")]
        for path in shots:
            s += [figure(path, path.stem.replace("_", " "), max_h=10 * cm)]

    def page_number(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 1 * cm, str(doc.page))

    SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm
                      ).build(s, onLaterPages=page_number)
    print(f"Confusion matrix: {matrix}")
    print(f"Screenshots included: {len(shots)}")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
