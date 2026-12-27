"""Review selected images one by one and pixelate private areas by hand.

Drag a box with the mouse over a face, number plate or phone number.
Keys:  s = save and next    u = undo last box
       x = leave this photo out    q = quit (run again to resume)

Input:  data/processed/selected_images   (never changed)
Output: data/processed/upload_images     (upload only from this folder)
"""
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE = PROCESSED / "selected_images"
TARGET = PROCESSED / "upload_images"
EXCLUDED = PROCESSED / "excluded_images.txt"
WINDOW = "Privacy review"
MAX_WIDTH, MAX_HEIGHT = 1200, 700


def pixelate(image, box):
    """Pixelate box = (x1, y1, x2, y2) in place."""
    x1, y1, x2, y2 = box
    region = image[y1:y2, x1:x2]
    h, w = region.shape[:2]
    if h == 0 or w == 0:
        return
    scale = 6 / max(h, w)  # at most 6 blocks on the longer side
    small = cv2.resize(region, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    image[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def review(path):
    """Show one image. Return (key, image with pixelated boxes)."""
    original = cv2.imread(str(path))
    if original is None:
        print(f"Could not read {path.name}")
        return "skip", None

    height, width = original.shape[:2]
    scale = min(MAX_WIDTH / width, MAX_HEIGHT / height, 1.0)
    boxes, drag = [], {"start": None, "end": None}

    def to_original(x, y):
        return (min(max(round(x / scale), 0), width),
                min(max(round(y / scale), 0), height))

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"] = drag["end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"]:
            drag["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"]:
            (ax, ay), (bx, by) = drag["start"], (x, y)
            x1, y1 = to_original(min(ax, bx), min(ay, by))
            x2, y2 = to_original(max(ax, bx), max(ay, by))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
            drag["start"] = None

    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        result = original.copy()
        for box in boxes:
            pixelate(result, box)
        view = cv2.resize(result, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if drag["start"]:
            cv2.rectangle(view, drag["start"], drag["end"], (0, 0, 255), 2)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "q", None
        if key == ord("u") and boxes:
            boxes.pop()
        elif key in (ord("s"), ord("x"), ord("q")):
            return chr(key), result


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    excluded = set(EXCLUDED.read_text(encoding="utf-8").split()) if EXCLUDED.exists() else set()
    images = sorted(SOURCE.glob("*.jpg"))
    pending = [p for p in images if p.name not in excluded and not (TARGET / p.name).exists()]
    print(f"Selected: {len(images)}   Still to review: {len(pending)}")

    cv2.namedWindow(WINDOW)
    for number, path in enumerate(pending, start=1):
        print(f"{number}/{len(pending)}  {path.name}")
        cv2.setWindowTitle(WINDOW, WINDOW)
        key, result = review(path)
        if key == "q":
            break
        if key == "x":
            with EXCLUDED.open("a", encoding="utf-8") as f:
                f.write(path.name + "\n")
        elif key == "s":
            if not cv2.imwrite(str(TARGET / path.name), result, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                print(f"Could not save {path.name}")
                break
    cv2.destroyAllWindows()

    left_out = len(EXCLUDED.read_text(encoding="utf-8").split()) if EXCLUDED.exists() else 0
    print(f"Ready for upload: {len(list(TARGET.glob('*.jpg')))}   Left out: {left_out}")


if __name__ == "__main__":
    main()
