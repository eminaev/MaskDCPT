
from pathlib import Path
from collections import Counter
import csv
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "converted"
OUT = ROOT / "results" / "dataset_audit"
OUT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
rows = []
class_rows = []

for yaml_path in sorted(DATA.rglob("*.yaml")):
    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "names" not in cfg:
            continue

        root = Path(cfg.get("path") or yaml_path.parent)
        if not root.is_absolute():
            root = (yaml_path.parent / root).resolve()

        names = cfg["names"]
        if isinstance(names, list):
            names = dict(enumerate(names))
        names = {int(k): str(v) for k, v in names.items()}

        for split in ("train", "val", "test"):
            value = cfg.get(split)
            if not value:
                continue

            paths = value if isinstance(value, list) else [value]
            images = []

            for item in paths:
                p = Path(item)
                if not p.is_absolute():
                    p = root / p

                if p.is_dir():
                    images.extend(
                        f for f in p.rglob("*")
                        if f.suffix.lower() in IMAGE_EXTS
                    )
                elif p.is_file() and p.suffix == ".txt":
                    for line in p.read_text(encoding="utf-8").splitlines():
                        candidate = Path(line.strip())
                        if not candidate.is_absolute():
                            candidate = root / candidate
                        if candidate.is_file():
                            images.append(candidate)
                elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    images.append(p)

            images = sorted(set(images))
            counts = Counter()
            missing_labels = 0
            malformed_labels = 0
            total_objects = 0

            for image in images:
                parts = list(image.parts)
                if "images" not in parts:
                    missing_labels += 1
                    continue

                idx = parts.index("images")
                parts[idx] = "labels"
                label = Path(*parts).with_suffix(".txt")

                if not label.exists():
                    missing_labels += 1
                    continue

                for line in label.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    fields = line.split()
                    if len(fields) != 5:
                        malformed_labels += 1
                        continue
                    try:
                        class_id = int(fields[0])
                        values = [float(v) for v in fields[1:]]
                        if not all(0 <= v <= 1 for v in values):
                            malformed_labels += 1
                            continue
                    except ValueError:
                        malformed_labels += 1
                        continue

                    counts[class_id] += 1
                    total_objects += 1

            rows.append({
                "yaml": str(yaml_path.relative_to(ROOT)),
                "split": split,
                "images": len(images),
                "objects": total_objects,
                "missing_label_files": missing_labels,
                "malformed_label_rows": malformed_labels,
                "classes_present": len(counts),
                "class_ids": ",".join(map(str, sorted(counts))),
            })

            for class_id, count in sorted(counts.items()):
                class_rows.append({
                    "yaml": str(yaml_path.relative_to(ROOT)),
                    "split": split,
                    "class_id": class_id,
                    "class_name": names.get(class_id, "UNKNOWN"),
                    "objects": count,
                })

    except Exception as e:
        print(f"ERROR: {yaml_path}: {e}")

for filename, data in (
    ("dataset_summary.csv", rows),
    ("dataset_classes.csv", class_rows),
):
    if not data:
        continue
    with (OUT / filename).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

print("\nDATASET AUDIT")
for r in rows:
    print(
        f"{r['yaml']} | {r['split']:5s} | "
        f"images={r['images']:6d} | "
        f"objects={r['objects']:7d} | "
        f"classes={r['class_ids']} | "
        f"missing={r['missing_label_files']} | "
        f"invalid={r['malformed_label_rows']}"
    )

print(f"\nSaved to: {OUT}")
