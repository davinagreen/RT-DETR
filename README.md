# AgroPest-12 Insect Detection & Classification

**COMP9517 Computer Vision (UNSW) — Full group project comparing traditional ML, YOLO, Faster R-CNN, and RT-DETR on agricultural pest images.**

[![Course](https://img.shields.io/badge/Course-COMP9517-blue)](https://www.unsw.edu.au/course-outlines/course-outline#year=2025&term=Term%203&deliveryMode=In%20Person&deliveryFormat=Standard&teachingTerm=Term%203&courseCode=COMP9517&activityGroupId=1)
[![Dataset](https://img.shields.io/badge/Dataset-AgroPest--12-green)](https://www.kaggle.com/datasets/swlee1/agropest12)

> End-to-end pipeline: preprocessing → training → evaluation → visualization across **4 detector families** on 12 insect classes.

## Overview

This repository implements and compares **four families of methods** for detecting and classifying **12 insect pest classes** on the [AgroPest-12](https://www.kaggle.com/datasets/swlee1/agropest12) dataset:

| Approach | Folder | Highlights |
|----------|--------|------------|
| Traditional CV | [`traditional_models/`](traditional_models/) | HOG+SVM, ORB+KNN, color-histogram RF baselines |
| YOLO v8 / v11 | [`yolo/`](yolo/) | Real-time detectors (`n` / `s` / `m`), batch training & comparison |
| Faster R-CNN | [`faster_R_CNN/`](faster_R_CNN/) | Two-stage detector, ResNet backbone, mAP evaluation |
| **RT-DETR** | [`RT-DETR/`](RT-DETR/) | Real-time transformer detector; class-imbalance experiments |

A shared **[preprocessing pipeline](data_preprocess/)** (denoise, CLAHE, sharpening, illumination normalization) is applied before training.

**Takeaway:** YOLO11-n offered the best accuracy–speed trade-off; Faster R-CNN achieved the highest mAP at higher latency.

## Project structure

```
├── data_preprocess/      # Shared image preprocessing
├── traditional_models/   # Classical baselines + JSON/CSV results
├── yolo/                 # YOLO training, comparison scripts
├── faster_R_CNN/         # Faster R-CNN train / eval / visualize
├── RT-DETR/              # RT-DETR Colab notebook + README
├── requirements.txt
├── TEAM.md
└── README.md
```

## Quick start

```bash
git clone https://github.com/davinagreen/AgroPest-12-Insect-Detection-Multi-Model-Comparison.git
cd AgroPest-12-Insect-Detection-Multi-Model-Comparison
pip install -r requirements.txt
```

1. Download **AgroPest-12** from Kaggle and arrange as YOLO format (see [`RT-DETR/RT-DETR README.md`](RT-DETR/RT-DETR%20README.md)).
2. (Optional) Run preprocessing: see [`data_preprocess/PREPROCESSING_README.md`](data_preprocess/PREPROCESSING_README.md).
3. Pick a model folder and follow its README.

### Examples

```bash
# Traditional baselines
python traditional_models/traditional_all_models.py

# YOLO (single model or batch — see yolo/yolo_README.md)
bash yolo/run_trainings.sh

# Faster R-CNN
python faster_R_CNN/train_faster_rcnn.py

# RT-DETR — open RT-DETR/RT_DETR Model and Class Imbalance Experiment.ipynb (Colab recommended)
```

## Evaluation

Metrics reported across methods include **mAP@0.5**, **mAP@0.5:0.95**, precision/recall/F1, and inference time. See experiment outputs under each model directory and the project report (course submission).

## Team

| Member | Contribution |
|--------|----------------|
| Junxian Zhu | Preprocessing, video, report |
| Penghui Wang | Traditional ML models |
| Yi Yang | YOLO |
| **Davina Zeng** | **RT-DETR** |
| Xiao Yun | Faster R-CNN |

Details: [`TEAM.md`](TEAM.md)

## Acknowledgements

- Course: COMP9517 Computer Vision, UNSW Sydney (2025 T3)
- Dataset: AgroPest-12 (Kaggle)
- Libraries: [Ultralytics](https://github.com/ultralytics/ultralytics), PyTorch, OpenCV

## License

Academic coursework — contact authors before commercial use.
