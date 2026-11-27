from pathlib import Path
import random
import cv2

DATASET = Path(__file__).resolve().parents[2] / "data" / "dawn"
OUTPUT = Path(__file__).resolve().parents[2] / "results" / "dawn_label_preview"

IMAGES_DIR = DATASET / "images"
LABELS_DIR = DATASET / "labels"

OUTPUT.mkdir(parents=True, exist_ok=True)

images = list(IMAGES_DIR.glob("*.*"))

random.seed(42)
sample = random.sample(images, min(40, len(images)))

for img_path in sample:
    label_path = LABELS_DIR / f"{img_path.stem}.txt"

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[SKIP IMAGE] {img_path}")
        continue

    h, w = img.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            cls, xc, yc, bw, bh = map(float, line.split())
            cls = int(cls)

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                str(cls),
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

    out_path = OUTPUT / img_path.name
    cv2.imwrite(str(out_path), img)

print(f"Saved previews to: {OUTPUT}")