from pathlib import Path
import cv2

DATASET = Path(__file__).resolve().parents[2] / "data" / "dawn"
OUTPUT = Path(__file__).resolve().parents[2] / "results" / "dawn_unknown_classes_preview"

IMAGES_DIR = DATASET / "images"
LABELS_DIR = DATASET / "labels"

TARGET_CLASSES = {2, 7, 8}

OUTPUT.mkdir(parents=True, exist_ok=True)

saved = 0
max_save = 80

for label_path in LABELS_DIR.glob("*.txt"):
    lines = label_path.read_text().splitlines()

    target_lines = []
    for line in lines:
        if not line.strip():
            continue
        cls = int(line.split()[0])
        if cls in TARGET_CLASSES:
            target_lines.append(line)

    if not target_lines:
        continue

    img_path = None
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = IMAGES_DIR / f"{label_path.stem}{ext}"
        if candidate.exists():
            img_path = candidate
            break

    if img_path is None:
        continue

    img = cv2.imread(str(img_path))
    if img is None:
        continue

    h, w = img.shape[:2]

    for line in target_lines:
        cls, xc, yc, bw, bh = map(float, line.split())
        cls = int(cls)

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            str(cls),
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

    out_path = OUTPUT / img_path.name
    cv2.imwrite(str(out_path), img)

    saved += 1
    if saved >= max_save:
        break

print(f"Saved {saved} previews to: {OUTPUT}")