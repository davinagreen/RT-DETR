
# File Structure #

```
yolo/
├── model_training.py                      # Model training script
├── fine-tuning/                           # Fine-tuning experiments
│   └── train_yolo_ft.sh
│
├── compare_models.py                      # Model evaluation script
├── compare_results.csv                    # Aggregated results table                                 # Unified run output directory
└── run_trainings.sh                       # Batch training launch script
```


# Introduction (why choose YOLO-series models) #

- YOLO (You Only Look Once) is a one-stage detector that directly predicts bounding boxes and classes from the input image. Compared with two-stage methods (e.g., Faster R-CNN), YOLO variants usually offer much faster inference, which is suitable for real-time or low-latency scenarios such as in-field pest monitoring and edge deployment.
- Compared to traditional machine learning approaches (hand-crafted features + classifier, e.g., HOG+SVM), deep learning detectors learn features end-to-end and are generally more robust to complex backgrounds and scale variations; they also scale better with labeled data.
- Classification networks like ResNet50 solve a different problem: image-level classification. To perform detection one typically uses a classification backbone (e.g., ResNet50) together with a detection head; a pure classification network cannot localize objects by itself.
- YOLOv8 and recent YOLO variants improve architecture, training strategies, and inference efficiency. Ultralytics' implementations are easy to use and provide a good speed/accuracy trade-off, making YOLO a reasonable choice for this project.

# YOLO Model Evaluation Results

This project evaluates several YOLO models (YOLOv8, YOLOv11) with different training epochs and fine-tuning strategies on our dataset. Metrics include Precision, Recall, F1-score, AUC@0.5, and AUC@0.5:0.95.

## Results
| Model | Prep | LR   | Opt   | Epoch | Batch | mAP50 | mAP50–90 | ACC  |
| ----- | ---- | ---- | ----- | ----- | ----- | ----- | -------- | ---- |
| 11m   | Y    | 0.00 | Adam  | 50    | 4     | 0.77  | 0.46     | 0.93 |
| 11m   | Y    | 0.00 | Adam  | 10    | 4     | 0.63  | 0.37     | 0.87 |
| 11n   | Y    | 0.00 | Adam  | 50    | 4     | 0.78  | 0.46     | 0.92 |
| 11n   | Y    | 0.00 | Adam  | 10    | 4     | 0.68  | 0.39     | 0.89 |
| 11s   | Y    | 0.00 | Adam  | 50    | 4     | 0.77  | 0.46     | 0.93 |
| 11s   | Y    | 0.00 | Adam  | 10    | 4     | 0.68  | 0.41     | 0.90 |
| 8m    | Y    | 0.00 | Adam  | 200   | 16    | 0.83  | 0.50     | 0.94 |
| 8m    | Y    | 0.00 | Adam  | 50    | 4     | 0.76  | 0.45     | 0.93 |
| 8m    | Y    | 0.00 | Adam  | 10    | 4     | 0.71  | 0.41     | 0.90 |
| 8n    | Y    | 0.00 | Adam  | 50    | 4     | 0.77  | 0.45     | 0.93 |
| 8n    | Y    | 0.00 | Adam  | 150   | 16    | 0.75  | 0.45     | 0.92 |
| 8n    | Y    | 0.00 | Adam  | 10    | 4     | 0.67  | 0.38     | 0.89 |
| 8n    | Y    | 0.00 | SGD   | 20    | 8     | 0.63  | 0.36     | 0.87 |
| 8n    | Y    | 0.00 | AdamW | 10    | 110   | 0.59  | 0.32     | 0.84 |
| 8n    | N    | 0.00 | Adam  | 50    | 114   | 0.22  | 0.09     | 0.65 |
| 8s    | Y    | 0.00 | Adam  | 50    | 4     | 0.76  | 0.44     | 0.93 |
| 8s    | Y    | 0.00 | Adam  | 10    | 4     | 0.66  | 0.37     | 0.89 |


## Key Observations

- Training for more epochs (50 vs 10) consistently improves all metrics across all model sizes.
- Larger models (`m` > `s` > `n`) generally achieve better F1-scores and AUC with sufficient training.
- **Full fine-tuning achieves the best performance**: The FT YOLO8m with 200 epochs reaches the highest scores (F1: 0.8190, AUC@0.5: 0.8258, AUC@0.5:0.95: 0.5004), significantly outperforming all standard pre-trained models.
- **Fine-tuning strategy matters**: Full fine-tuning substantially outperforms partial fine-tuning approaches (head-only or frozen layers), showing the importance of allowing the entire network to adapt to the specific dataset.
- Limited fine-tuning strategies (head fine-tuning with augmentation, head freeze) show inferior performance compared to both standard training and full fine-tuning, suggesting these conservative approaches may hinder learning dataset-specific features.

## Discussion

### 1. Impact of Model Architecture

- YOLO11 variants slightly outperform YOLO8, likely due to improved feature extraction and network design.
- Larger models improve detection metrics but require more computational resources.

### 2. Effect of Training Epochs

- Extending training from 10 to 50 epochs improves F1-score by up to ~0.13 (YOLO11n) and increases AUC metrics significantly.
- Overfitting should be monitored if training is further extended.

### 3. Effectiveness of Fine-tuning

**Full Fine-tuning Performance:**
- The FT YOLO8m (200 epochs) achieves the best overall results with Precision: 0.8979, Recall: 0.7347, F1: 0.8190, AUC@0.5: 0.8258, and AUC@0.5:0.95: 0.5004.
- Compared to the baseline YOLO8m-50epoch, full fine-tuning improves F1-score by **21%** (from 0.6763 to 0.8190) and AUC@0.5:0.95 by **12%** (from 0.4461 to 0.5004).
- The FT YOLO8n (150 epochs) also shows strong performance (F1: 0.7610), outperforming standard YOLO8n-50epoch (F1: 0.6975).

**Impact of Fine-tuning Strategy:**
- **Full network fine-tuning** allows all layers to adapt to the specific dataset, achieving superior performance.
- **Partial fine-tuning approaches** (head-only fine-tuning with augmentation: F1 0.5901, head freeze: F1 0.5962) perform significantly worse than both standard training and full fine-tuning.
- Freezing backbone layers or only fine-tuning the detection head may prevent the model from learning important domain-specific low-level features.

**Training Duration:**
- Extended training (150-200 epochs) during fine-tuning enables better convergence and feature adaptation compared to shorter training cycles (10-20 epochs).
- The performance gain justifies the increased computational cost for applications requiring high accuracy.

### 4. Practical Considerations

**Model Selection by Use Case:**
- **High-accuracy applications** (e.g., critical pest identification in agriculture): Use FT YOLO8m-200epoch for maximum performance (F1: 0.8190, AUC@0.5: 0.8258).
- **Balanced performance applications**: YOLO11n-50epoch or YOLO11s-50epoch offer strong results (F1: 0.7945, 0.7543) with lower computational requirements.
- **Resource-constrained scenarios** (edge devices, real-time processing): YOLO8n-10epoch or YOLO11n-10epoch provide reasonable performance with minimal computational cost.

**Training Strategy Recommendations:**
- For new datasets with sufficient data, **full fine-tuning** (150-200 epochs) is strongly recommended over partial fine-tuning.
- Avoid head-only fine-tuning or layer freezing unless computational resources are extremely limited.
- Standard training from scratch can be effective for medium models (YOLO11m-50epoch: F1 0.7756) when fine-tuning infrastructure is unavailable.

**Precision vs Recall Trade-offs:**
- FT YOLO8m achieves high precision (0.8979) while maintaining good recall (0.7347), making it suitable for applications requiring accurate detections with acceptable false negative rates.
- YOLO11 models tend to have slightly better balanced precision-recall profiles compared to YOLO8 models at similar sizes.

### 5. Future Work

**Model Optimization:**
- Investigate intermediate fine-tuning strategies (e.g., partial layer unfreezing schedules) to find a balance between performance and training efficiency.
- Explore model distillation to transfer knowledge from the high-performing FT YOLO8m to smaller, faster models.
- Experiment with different learning rate schedules and warmup strategies specifically for fine-tuning.

**Dataset and Augmentation:**
- Evaluate models on more diverse datasets to test cross-domain generalization.
- Investigate why augmentation during head fine-tuning (FT head finetune aug) underperformed and optimize augmentation strategies.
- Expand dataset size and diversity to further improve fine-tuning performance.

**Ensemble and Advanced Techniques:**
- Create ensemble models combining multiple fine-tuned variants to improve robustness.
- Explore test-time augmentation (TTA) to boost inference performance.
- Investigate self-supervised pre-training on unlabeled domain-specific data before fine-tuning.

**Deployment:**
- Optimize FT YOLO8m for inference speed through quantization or pruning while maintaining accuracy.
- Benchmark inference speeds on target hardware (edge devices, mobile platforms) for practical deployment scenarios.

# literature review (foundational & practical reading) #

- Redmon et al., "You Only Look Once" (2016) — original YOLO.
- Redmon & Farhadi, "YOLOv3" (2018).
- Bochkovskiy et al., "YOLOv4" (2020).
- Wang et al., "YOLOv7" (2022).
- Ren et al., "Faster R-CNN" (2015).
- Liu et al., "SSD" (2016).
- Lin et al., "Focal Loss for Dense Object Detection" (RetinaNet, 2017).
- He et al., "Deep Residual Learning" (ResNet, 2016).
- Ultralytics YOLO docs (practical usage of YOLOv5/YOLOv8).
- YOLO Master https://github.com/datawhalechina/yolo-master
- Explore Ultralytics YOLOv8 https://docs.ultralytics.com/models/yolov8/
- Explore Ultralytics YOLOv11 https://docs.ultralytics.com/models/yolo11/

