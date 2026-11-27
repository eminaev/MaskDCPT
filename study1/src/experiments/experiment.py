from dataclasses import dataclass
from pathlib import Path
import shutil
import cv2

from src.core.dataset import DetectionDataset
from src.core.preprocessor import ImagePreprocessor
from src.core.detector import YoloDetector
from src.core.cache import DatasetCache, DatasetCacheKey
from src.utils.yolo_yaml import write_yolo_yaml
from src.reports.collect_yolo_results import append_experiment_summary


@dataclass
class Experiment:
    dataset: DetectionDataset
    preprocessor: ImagePreprocessor
    detector: YoloDetector
    project_root: Path
    force_rebuild: bool = False

    def run(self) -> None:
        experiment_name = self._experiment_name()

        if self.preprocessor.name == "none":
            data_yaml = self.dataset.yaml_path
        else:
            processed_root = self._get_or_create_processed_dataset()
            data_yaml = write_yolo_yaml(
                dataset_root=processed_root,
                yaml_name=f"{experiment_name}.yaml",
                split=self.dataset.split,
            )

        result = self.detector.validate(
            data_yaml=data_yaml,
            project=self.project_root / "runs" / "experiments",
            name=experiment_name,
        )

        append_experiment_summary(
            summary_csv=self.project_root / "results" / "experiments_summary.csv",
            experiment_name=experiment_name,
            dataset=self.dataset.name,
            preprocessor=self.preprocessor.name,
            model=self.detector.model,
            result=result,
        )

    def _experiment_name(self) -> str:
        model_name = Path(self.detector.model).stem
        return f"{self.dataset.name}_{self.preprocessor.name}_{model_name}"

    def _get_or_create_processed_dataset(self) -> Path:
        cache = DatasetCache(self.project_root / "data" / "cache")

        key = DatasetCacheKey(
            dataset_name=self.dataset.name,
            preprocessor_name=self.preprocessor.name,
            split=self.dataset.split,
            version="v1",
        )

        output_root = cache.get_path(key)

        if cache.exists(key) and not self.force_rebuild:
            print(f"Using cached dataset: {output_root}")
            return output_root

        print(f"Building cached dataset: {output_root}")
        return self._build_processed_dataset(output_root)

    def _build_processed_dataset(self, output_root: Path) -> Path:
        output_images = output_root / "images" / self.dataset.split
        output_labels = output_root / "labels" / self.dataset.split

        if output_root.exists():
            shutil.rmtree(output_root)

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(self.dataset.images_dir.glob("*.*"))

        processed = 0
        skipped = 0

        for image_path in image_paths:
            label_path = self.dataset.labels_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                skipped += 1
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                skipped += 1
                continue

            result = self.preprocessor.apply(image)

            cv2.imwrite(str(output_images / image_path.name), result)

            # labels маленькие, их можно копировать.
            # изображения — главный объём, но они нужны обработанными.
            shutil.copy2(label_path, output_labels / label_path.name)

            processed += 1

            if processed % 250 == 0:
                print(f"Processed: {processed}/{len(image_paths)}")

        print(f"Prepared cached dataset: {output_root}")
        print(f"Processed images: {processed}")
        print(f"Skipped images: {skipped}")

        return output_root