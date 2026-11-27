import argparse
from pathlib import Path

from src.datasets.registry import get_dataset
from src.preprocessors.registry import get_preprocessor
from src.core.detector import YoloDetector
from src.experiments.experiment import Experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "rtts",
            "dawn",
            "acdc",
            "coco",
            "bdd100k",
            "coco_road8",
        ],
    )

    parser.add_argument(
        "--preprocessor",
        required=True,
        choices=["none", "clahe", "dcp", "gamma", "retinex", "msrcr"],
    )

    parser.add_argument(
        "--model",
        default="yolov8s.pt",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--device",
        default="0",
    )

    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild cached preprocessed dataset even if it already exists.",
    )
    

    return parser.parse_args()


def main():
    args = parse_args()

    dataset = get_dataset(args.dataset)
    preprocessor = get_preprocessor(args.preprocessor)

    detector = YoloDetector(
        model=args.model,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    experiment = Experiment(
        dataset=dataset,
        preprocessor=preprocessor,
        detector=detector,
        project_root=PROJECT_ROOT,
        force_rebuild=args.force_rebuild,
    )

    experiment.run()


if __name__ == "__main__":
    main()