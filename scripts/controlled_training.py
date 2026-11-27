import argparse
import json
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", default="pretrained_models/yolo11s.pt")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--project", default=os.path.abspath("runs/controlled"))
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    model = YOLO(args.weights)
    result = model.train(data=args.data, epochs=args.epochs, imgsz=640, batch=16, seed=args.seed, deterministic=True, optimizer="AdamW", lr0=0.001, freeze=10, workers=16, project=args.project, name=args.name, exist_ok=True, plots=False, val=True)
    json.dump({"weights": str(result.save_dir / "weights/best.pt"), "metrics": result.results_dict}, open(os.path.join(result.save_dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
