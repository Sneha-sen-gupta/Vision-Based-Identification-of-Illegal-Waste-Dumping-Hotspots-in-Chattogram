"""Hide faces, number plates and phone numbers on the extra training photos.
Keys: s save, u undo, x leave out, q quit (run again to resume)."""
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
SOURCE = DATA / "extra_selected"
OUT = DATA / "extra_upload"
EXCLUDED = DATA / "extra_excluded.txt"
WINDOW = "s save | u undo | x leave out | q quit"


def pixelate(image, box):
    x1, y1, x2, y2 = box
    part = image[y1:y2, x1:x2]
    h, w = part.shape[:2]
    small = cv2.resize(part, (min(6, w), min(6, h)))
    image[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def review(path):
    original = cv2.imread(str(path))
    scale = min(1.0, 1200 / original.shape[1], 700 / original.shape[0])
    boxes, drag = [], {}

    def draw():
        image = original.copy()
        for box in boxes:
            pixelate(image, box)
        return image

    def show(current=None):
        view = cv2.resize(draw(), None, fx=scale, fy=scale)
        if current:
            cv2.rectangle(view, drag["start"], current, (0, 255, 255), 2)
        cv2.imshow(WINDOW, view)

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and "start" in drag:
            show((x, y))
        elif event == cv2.EVENT_LBUTTONUP and "start" in drag:
            sx, sy = drag.pop("start")
            height, width = original.shape[:2]
            x1, x2 = sorted(max(0, min(width, round(v / scale))) for v in (sx, x))
            y1, y2 = sorted(max(0, min(height, round(v / scale))) for v in (sy, y))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
            show()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse)
    show()
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("u") and boxes:
            boxes.pop()
            show()
        elif key in (ord("s"), ord("x"), ord("q")):
            return chr(key), draw()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    excluded = set(EXCLUDED.read_text().split()) if EXCLUDED.exists() else set()
    photos = sorted(SOURCE.glob("*.jpg"))
    todo = [p for p in photos if p.name not in excluded and not (OUT / p.name).exists()]
    print(f"Extra photos: {len(photos)}   Still to review: {len(todo)}")
    for number, path in enumerate(todo, 1):
        print(f"{number}/{len(todo)}  {path.name}")
        key, image = review(path)
        if key == "q":
            break
        if key == "x":
            with EXCLUDED.open("a") as f:
                f.write(path.name + "\n")
            excluded.add(path.name)
        else:
            cv2.imwrite(str(OUT / path.name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.destroyAllWindows()
    print(f"Ready for upload: {len(list(OUT.glob('*.jpg')))}   Left out: {len(excluded)}")


if __name__ == "__main__":
    main()
