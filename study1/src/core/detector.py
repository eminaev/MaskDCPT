from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO


@dataclass
class YoloValidationResult:
    run_dir: Path
    precision: float
    recall: float
    map50: float
    map50_95: float


@dataclass
class YoloDetector:
    model: str = "yolov8s.pt"
    imgsz: int = 640
    batch: int = 8
    device: str = "0"

    def validate(self, data_yaml: Path, project: Path, name: str) -> YoloValidationResult:
        yolo_model = YOLO(self.model)

        metrics = yolo_model.val(
            data=str(data_yaml),
            imgsz=self.imgsz,
            batch=self.batch,
            device=self.device,
            project=str(project),
            name=name,
            exist_ok=True,
        )

        run_dir = Path(metrics.save_dir)

        return YoloValidationResult(
            run_dir=run_dir,
            precision=float(metrics.box.mp),
            recall=float(metrics.box.mr),
            map50=float(metrics.box.map50),
            map50_95=float(metrics.box.map),
        )