from pathlib import Path
from ultralytics import YOLO
import pandas as pd

MODEL_PATH = Path("models/longer/weights/best.pt")
TEST_IMAGES = Path("data/processed/dataset_split/test/images")
TEST_LABELS = Path("data/processed/dataset_split/test/labels")
CONFIDENCE = 0.5

CLASSES = ["bin", "garbage_pile"]

model = YOLO(str(MODEL_PATH))

results = []

for image_path in sorted(TEST_IMAGES.iterdir()):
    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    label_path = TEST_LABELS / (image_path.stem + ".txt")

    if not label_path.exists():
        raise FileNotFoundError(f"Missing label: {label_path}")

    # Actual image-level classes from ground-truth annotations
    actual = set()

    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if parts:
            actual.add(int(float(parts[0])))

    # Model-predicted image-level classes
    prediction = model.predict(
        source=str(image_path),
        conf=CONFIDENCE,
        verbose=False
    )[0]

    predicted = set()

    if prediction.boxes is not None:
        predicted = set(
            int(class_id)
            for class_id in prediction.boxes.cls.tolist()
        )

    actual_bin = 0 in actual
    actual_pile = 1 in actual
    predicted_bin = 0 in predicted
    predicted_pile = 1 in predicted

    correct = (
        actual_bin == predicted_bin
        and actual_pile == predicted_pile
    )

    results.append({
        "image": image_path.name,
        "actual_bin": actual_bin,
        "predicted_bin": predicted_bin,
        "actual_garbage_pile": actual_pile,
        "predicted_garbage_pile": predicted_pile,
        "correct_image_classification": correct
    })

df = pd.DataFrame(results)

if len(df) == 0:
    raise RuntimeError("No test images were evaluated.")

accuracy = df["correct_image_classification"].mean() * 100

output = Path("reports")
output.mkdir(exist_ok=True)

csv_path = output / "image_level_classification_results.csv"
df.to_csv(csv_path, index=False)

print("\n========== IMAGE-LEVEL EVALUATION ==========")
print("Model:", MODEL_PATH)
print("Confidence threshold:", CONFIDENCE)
print("Total test images:", len(df))
print("Correctly classified images:",
      int(df["correct_image_classification"].sum()))
print("Incorrectly classified images:",
      int((~df["correct_image_classification"]).sum()))
print(f"Image-level exact-match accuracy: {accuracy:.2f}%")
print("Results saved to:", csv_path)
print("\n============================================")
