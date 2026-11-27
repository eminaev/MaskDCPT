# Study I: baselines, classical enhancement, and detector fine-tuning

This folder holds the code, the results, and the trained weights of Study I of the paper "Enhance, Restore, or Adapt? An Empirical Study of YOLO Object Detection under Adverse Imaging Conditions". Study II, which covers the learned restoration front end, is described in `../STUDY2.md` at the root of the repository.

## Contents

| Path | Purpose | Paper |
|---|---|---|
| `src/preprocessors/` | The five classical operators and the preprocessor registry | Section 3.3 |
| `src/corruptions/` | The synthetic corruptions applied to COCO and ACDC | Sections 3.2, 4.1 |
| `src/converters/` | Conversion of the datasets to the YOLO format | Section 3.2 |
| `src/datasets/` | Dataset registry and splits | Section 3.2 |
| `src/detectors/` | Wrappers around the Ultralytics detectors | Section 3.1 |
| `src/experiments/` | Runner of the experiment grid | Sections 4.1, 4.2 |
| `src/reports/`, `src/visualization/` | Report generation and figures | Sections 4.1, 4.2 |
| `tools/` | Dataset preparation, training, and table generation | Sections 3.2, 3.5, 4.4 |
| `results/` | The metrics of every run of the study | Tables 4 to 13, A1 to A5 |
| `manifests/` | Per-file manifests of the datasets and the corruptions | Section 3.6 |
| `runs/training/` | Training curves and the trained weights of the three fine-tuned detectors | Section 4.4 |
| `yolov8s.pt`, `yolo11s.pt`, `yolo26s.pt` | The pretrained detectors used in the study | Section 3.1 |

## The images are not redistributed

The datasets are public and are not part of this repository. Every dataset is downloaded from its original source and prepared with the scripts in `tools/`. The manifests under `manifests/` record the file names of each dataset and each corruption, so that a run can be reproduced exactly. The lists of the images used in the study are also released at the root of the repository under `data/lists/`.

To prepare the data, run the conversion scripts in this order; each one writes a YAML configuration that the training and evaluation scripts then take as input.

```bash
python tools/convert_bdd100k_json_study2.py
python tools/convert_acdc_to_yolo.py
python tools/build_dawn_split.py
python tools/convert_coco_val_to_yolo.py
python tools/create_road_subset.py
```

The paths at the root of each script are relative to the script itself, so the repository can be placed anywhere.

## The results

`results/bdd100k_study2_studyI_18_experiments.csv` is the 18-run matrix of Section 4.2: three detectors with no preprocessing and with each of the five operators. The entries marked as reported earlier in that file carry rounded values from the original runs and are listed with their source in `results/recovered_bdd100k/`. `results/bdd100k_study2_cross_domain.csv` holds the cross-domain evaluation of the fine-tuned checkpoints, and `results/dataset_audit/` records the check of every dataset.

## The weights

`runs/training/` holds the three fine-tuned detectors: YOLO11s on mixed clean and CLAHE BDD100K images, YOLO26s on CLAHE-only BDD100K images, and YOLO11s on DAWN with and without CLAHE mixing. Each directory contains the arguments of the run, the training curve, and the weights.

## License

This code is released under the GNU Affero General Public License v3.0, as the rest of the repository. It imports Ultralytics, which uses the same license. The pretrained detectors in this folder carry the Ultralytics license.
