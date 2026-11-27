| Class      | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| ---------- | -----: | --------: | --------: | -----: | ----: | -------: |
| all        |   4321 |     41186 |     0.698 |  0.509 | 0.577 |    0.359 |
| person     |   2733 |     11364 |     0.801 |  0.687 | 0.754 |    0.522 |
| bicycle    |    412 |       698 |     0.556 |  0.503 | 0.517 |    0.309 |
| car        |   2990 |     25304 |     0.836 |  0.562 | 0.699 |    0.438 |
| motorcycle |    644 |      1231 |     0.653 |  0.441 | 0.490 |    0.254 |
| bus        |   1200 |      2589 |     0.645 |  0.353 | 0.425 |    0.270 |


Dataset: RTTS
Images: 4321
Instances: 41186
Model: YOLOv8s pretrained COCO
imgsz: 640
batch: 8
device: RTX 3060

all:
Precision: 0.698
Recall: 0.509
mAP50: 0.577
mAP50-95: 0.359
