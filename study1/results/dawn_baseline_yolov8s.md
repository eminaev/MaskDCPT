| Class      | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| ---------- | -----: | --------: | --------: | -----: | ----: | -------: |
| all        |   1026 |      7845 |     0.707 |  0.479 | 0.525 |    0.345 |
| person     |    210 |       477 |     0.827 |  0.637 | 0.718 |    0.448 |
| bicycle    |     20 |        26 |     0.782 |  0.269 | 0.312 |    0.200 |
| car        |   1010 |      6454 |     0.907 |  0.587 | 0.752 |    0.506 |
| motorcycle |     46 |        81 |     0.843 |  0.494 | 0.553 |    0.325 |
| bus        |    106 |       161 |     0.459 |  0.463 | 0.449 |    0.346 |
| truck      |    308 |       646 |     0.421 |  0.426 | 0.364 |    0.244 |

Dataset: DAWN
Images: 1026
Instances: 7845
Model: YOLOv8s pretrained COCO
imgsz: 640
batch: 8
device: RTX 3060

all:
Precision: 0.707
Recall: 0.479
mAP50: 0.525
mAP50-95: 0.345
