### AgroPest-12 — Insect Detection - RT-DETR Model

## 1.Overview


This notebook trains and evaluates an RT-DETR-L object detector on the 12-class AgroPest dataset with three training recipes and a high-score class-imbalance extension. All artifacts are saved to Google Drive under RUNS_DIR. One variable, MAIN_BEST, always points to the currently selected best weights so the same evaluation cells can be reused safely after any training.

## 2.Dataset

**（1）Dataset Structure**

The dataset should follow this structure:

```
crop-pests-dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/  (optional, for YOLO format)
├── valid/
│   ├── images/
│   └── labels/  (optional)
└── test/
    ├── images/
    └── labels/  (optional)
```

	
    
•	Key variables (defined in Cell 0)

•	YAML_PATH: dataset YAML (processed).

•	OUT_DIR: root of processed dataset 

•	RUNS_DIR: Drive folder for runs & reports, e.g. /content/drive/MyDrive/agropest/runs.

•	CLASS_NAMES: list of the 12 classes.

•	MAIN_BEST: path to the current best.pt (set by training/selection cells).

After an environment/kernel restart, re-run Cell 0 to restore these variables and re-import YOLO before validation or prediction.

**（2） Dataset Integration**

After preprocessing, we:

1. Copy the YOLO label files from the raw dataset to the processed dataset (`copy_yolo_labels`).
2. Generate a new Ultralytics dataset YAML (`write_ultralytics_yaml`) that points to the processed images and includes the correct class names.
3. Run `sanity_check_counts` to verify the number of images and labels per split.


## 3.Local Environment

   
	•	Python ≥ 3.10, CUDA GPU (T4/A100 or similar).
	•	pip install -U ultralytics opencv-python matplotlib scikit-learn




## 4.Model Architecture

**4.1 Model: RT-DETR**

We adopt **RT-DETR** (Real-Time DEtection TRansformer) as implemented in the Ultralytics library. This model combines a transformer-based backbone and detection head with efficient design choices to enable real-time detection while maintaining strong accuracy.

The baseline configuration uses:


- Input size: 640×640.
- Epochs: 10.
- Batch size: 16 (with fallback to 8 if GPU memory is limited).
- Optimizer and learning rate schedules are handled by Ultralytics defaults.

An OOM-safe mechanism detects out-of-memory errors and falls back to the smaller `rtdetr-s.pt` or smaller batch size.

**4.2 Model Configuration**

Key parameters in the configuration:

- `data_dir`: Path to dataset root directory
-  `Pretrained checkpoint`: `rtdetr-l.pt` (COCO-pretrained large model).
- `batch_size`: Batch size for training (16)
- `img_size`: Input image size (224)
- `num_epochs`: Number of training epochs (10)
- `lr`: Learning rate (0.01)
- `weight_decay`: Weight decay for regularization (0.01)



## 5. Fine-Tuning Strategy 

**5.1: Hyperparameter Scouting (`ft_scout_only`)**

The first fine-tuning strategy is a **two-step process**:

**1. Hyperparameter scouting**  
   We randomly sample a small configuration space:

   - Initial learning rate `lr0` ∈ {0.0010, 0.0015, 0.0020}
   - Mosaic augmentation strength `mosaic` ∈ {0.4, 0.6}
   - Mixup probability `mixup` ∈ {0.0, 0.05}
   - Image size `imgsz` = 640, batch size fixed.

   For each sampled configuration, we run a very short “scout” training (e.g., 3 epochs), then evaluate the validation performance (mAP50-95). This is cheap enough to run several trials but still informative about promising hyperparameter settings.

**2.Single-stage fine-tune**  
   We select the scout configuration and checkpoint achieving the highest validation mAP50-95, and then perform a **full fine-tune** at 640 resolution with these hyperparameters. A JSON log file records all tried configurations and their scores, making the tuning reproducible.

**5.2 Fine-Tuning Strategy 2: Two-Stage Resolution (640 → 768)**

The second strategy focuses on **resolution scheduling**:
- **Using base train model's parameters**
- **Stage A**: train for a small number of epochs at 640×640.
- **Stage B**: resume training from the best Stage A checkpoint at a higher resolution (768×768), with a potentially lower batch size to avoid OOM.

The intuition is that training first at lower resolution stabilises the model and reduces computational cost, while a short higher-resolution stage can help refine localisation and improve detection of small pests.

**5.3 Model Selection**

To choose the final model, we evaluate several candidate checkpoints:

- `rtdetr_main` (baseline training).
- `rtdetr_scout`
- `rtdetr_proc_640` (training on processed images at 640).
- `rtdetr_proc_768fin` (two-stage resolution training).

Each candidate is evaluated on the validation set using `model.val()`, and the one with the highest `mAP50-95` is selected as `MAIN_BEST`. All subsequent evaluation and prediction steps use this checkpoint.



## 6. Outputs

After training, the following files are generated:

- `checkpoints/best_model.pth`: Best model checkpoint
- `checkpoints/training_history.png`: Training curves
- `results/confusion_matrix.png`: Confusion matrix
- `results/results.json`: Detailed results
- `results/classification_report.json`: Classification metrics

## 7. Evaluation Metrics

The model is evaluated on the test set, and the following metrics are provided:

- mAP50-95,mAP50 as the top evaluation matrix
- Confusion matrix
- Classification report (Secondary metrics such as Test accuracy,precision, recall, F1-score..)
  
- `mAP50-95` – mean Average Precision over IoU thresholds from 0.5 to 0.95.
- `mAP50` – AP at IoU 0.5.
- `precision` – overall detection precision.
- `recall` – overall detection recall.
- `F1` – harmonic mean of precision and recall.

## 8. Class-Imbalance Study (Cell7.*)
   
1.Methods

We resample the training set to simulate severe imbalance and compare four regimes:

	1.	Baseline (balanced) — original processed dataset.
	2.	Imbalanced — downsample majority classes to create skew.
	3.	Reweighting — class-weighted loss via cls_weight/dataset weights.
	4.	Resampling — per-class oversampling + targeted augmentations (copy-paste/mosaic probability ↑).


2.Metrics
	•	mAP50;mAP50-95;Macro-F1 / macro-ROC-AUC deltas; AP gains for minority classes; speed-accuracy trade-offs.

## 9. Conclusion and Future Work

This project presents a complete, end-to-end pipeline for crop pest detection:

1. A tailored image preprocessing pipeline to improve data quality.
2. An RT-DETR detector trained on preprocessed images.
3. Two complementary fine-tuning strategies (hyperparameter scouting and two-stage resolution).
4. A detailed evaluation framework that reports detection metrics, classification metrics, and timing information.

In future work, we could:

- Incorporate more aggressive data augmentation (e.g., colour jitter, CutMix) tailored to agricultural scenarios.
- Extend the hyperparameter search to include optimizer type, weight decay, and more sophisticated learning-rate schedules.
- Perform per-class error analysis to understand which pest categories remain challenging and why.
- Explore lightweight variants of RT-DETR for deployment on edge devices in the field.

