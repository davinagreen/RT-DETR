# Faster R-CNN Pest Detection and Classification

A PyTorch implementation of Faster R-CNN for detecting and classifying 12 types of agricultural pests using the AgroPest-12 dataset.

## 🎯 Overview

This project implements a Faster R-CNN object detection model to identify and classify 12 different types of agricultural pests. The model is trained on the AgroPest-12 dataset and provides comprehensive evaluation metrics including mAP, precision, recall, F1 score, accuracy, and AUC.

**Key Features:**
- Faster R-CNN with ResNet-50 FPN backbone
- Support for both raw and preprocessed images
- Comprehensive evaluation metrics (mAP@0.5 and mAP@0.5:0.95)
- Automatic visualization of detection results
- Performance metrics visualization
- Hyperparameter tuning support

## 📊 Dataset

The AgroPest-12 dataset contains 12 pest categories:

1. **ants**
2. **bees**
3. **beetles**
4. **caterpillar**
5. **earthworms**
6. **earwigs**
7. **grasshoppers**
8. **moths**
9. **slugs**
10. **snails**
11. **wasps**
12. **weevils**

### Dataset Structure

```
.
├── train/
│   ├── images/     # 11,502 training images
│   └── labels/     # 11,502 YOLO format labels
├── valid/
│   ├── images/     # 1,095 validation images
│   └── labels/     # 1,095 YOLO format labels
└── test/
    ├── images/     # 546 test images
    └── labels/     # 546 YOLO format labels
```

**Label Format (YOLO):**
- Each image has a corresponding `.txt` file with the same name
- Format: `class_id x_center y_center width height` (all normalized 0-1)
- Example: `0 0.5 0.5 0.3 0.4` (class 0, center at (0.5, 0.5), width=0.3, height=0.4)

## 🚀 Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU or CPU
- PyTorch 2.0+

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `numpy<2.0.0,>=1.21.0`
- `Pillow>=9.0.0`
- `opencv-python>=4.5.0`
- `scikit-learn>=1.0.0`
- `matplotlib>=3.5.0`

## ⚡ Quick Start

### Complete Pipeline

Run the main script to automatically complete training, evaluation, and visualization:

```bash
python main_faster_rcnn.py
```

This will:
1. Train the Faster R-CNN model
2. Evaluate on validation and test sets
3. Generate prediction visualizations
4. Create metrics visualization charts

### Step-by-Step Execution

#### 1. Train the Model

```bash
python train_faster_rcnn.py
```

#### 2. Evaluate the Model

```bash
python evaluate_faster_rcnn.py
```

#### 3. Visualize Predictions

```bash
# Visualize test set (default: up to 100 images, threshold 0.5)
python visualize_faster_rcnn.py

# Custom: visualize all test images with threshold 0.6
python -c "import visualize_faster_rcnn as v; v.visualize_split(split='test', max_images=None, score_thresh=0.6)"
```

#### 4. Generate Metrics Charts

```bash
python metrics_visualization.py
```

## 📁 Project Structure

```
.
├── train_faster_rcnn.py          # Training script
├── evaluate_faster_rcnn.py       # Evaluation script
├── main_faster_rcnn.py            # Main pipeline script
├── visualize_faster_rcnn.py       # Prediction visualization
├── metrics_visualization.py       # Metrics chart generation
├── insect_dataset.py              # Dataset loader
├── data_preprocess.py             # Image preprocessing functions
├── requirements.txt               # Python dependencies
├── README.md                      # This file
│
├── train/                         # Training data
│   ├── images/
│   └── labels/
├── valid/                         # Validation data
│   ├── images/
│   └── labels/
├── test/                          # Test data
│   ├── images/
│   └── labels/
└── output/                        # Preprocessed images (optional)
```

## 🔧 Usage

### Training

The training script (`train_faster_rcnn.py`) will:
- Load preprocessed images from `output/` directory
- Train Faster R-CNN with ResNet-50 FPN backbone
- Save model checkpoints and final model
- Display training progress and loss

**Output:**
- `faster_rcnn_final.pth` - Final trained model
- `faster_rcnn_checkpoint_epoch_X.pth` - Training checkpoints

### Evaluation

The evaluation script (`evaluate_faster_rcnn.py`) computes:
- **Detection metrics**: mAP@0.5 and mAP@0.5:0.95 (COCO standard)
- **Classification metrics**: Precision, Recall, F1 Score, Accuracy, AUC
- **Per-class AP**: Average Precision for each pest category

**Output files:**
- `evaluation_results.json` - Complete evaluation results
- `evaluation_summary.csv` - Summary table
- `ap_per_class_valid@0.5.csv` - Per-class AP (validation, IoU=0.5)
- `ap_per_class_test@0.5.csv` - Per-class AP (test, IoU=0.5)
- `ap_per_class_valid@0.5:0.95.csv` - Per-class AP (validation, COCO standard)
- `ap_per_class_test@0.5:0.95.csv` - Per-class AP (test, COCO standard)

### Visualization

**Prediction Visualization:**
- Draws bounding boxes and labels on images
- Saves to `predictions/test/` directory
- Shows predicted class, confidence score, and bounding box

**Metrics Visualization:**
- Generates bar charts for per-class AP
- Creates comparison charts for validation vs test metrics
- Saves to `metrics_plots/` directory

## ⚙️ Configuration

### Hyperparameters

Edit `train_faster_rcnn.py` to modify training hyperparameters:

```python
# Training hyperparameters (global variables)
batch_size = 4          # Batch size (reduce if out of memory)
num_epochs = 10         # Number of training epochs
lr = 0.005             # Learning rate
momentum = 0.9         # SGD momentum
weight_decay = 0.0005  # Weight decay
```

### Using Preprocessed vs Raw Images

The code defaults to using preprocessed images from the `output/` directory. To use raw images, modify `train_faster_rcnn.py`:

```python
train_dataset = InsectDataset(
    images_dir=train_images_dir,
    labels_dir=train_labels_dir,
    transform=None,
    use_preprocessed=False,  # Change to False
    preprocessed_dir=None
)
```

### Learning Rate Scheduler

The training script supports different learning rate schedulers. Modify in `train_faster_rcnn.py`:

- `StepLR`: Decay at fixed intervals
- `CosineAnnealingLR`: Cosine annealing schedule
- `ReduceLROnPlateau`: Reduce on plateau

## 📈 Evaluation Metrics

### Detection Metrics

- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
  - More lenient metric
  - Higher values expected

- **mAP@0.5:0.95**: Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95 (COCO standard)
  - Stricter metric
  - Industry standard for object detection

### Classification Metrics

- **Precision**: Proportion of positive predictions that are actually positive
- **Recall**: Proportion of all positive examples that are correctly predicted
- **F1 Score**: Harmonic mean of Precision and Recall
- **Accuracy**: Proportion of all correct predictions
- **AUC**: Area Under the ROC Curve

### Interpreting Results

- **mAP@0.5 > 0.5**: Good model performance
- **mAP@0.5:0.95 > 0.3**: Good model performance (stricter)
- **Precision/Recall**: Balance between false positives and false negatives
- **F1 Score**: Overall classification performance

## 📄 Output Files

### Model Files
- `faster_rcnn_final.pth` - Final trained model
- `faster_rcnn_checkpoint_epoch_X.pth` - Training checkpoints

### Evaluation Results
- `evaluation_results.json` - Complete results in JSON format
- `evaluation_summary.csv` - Summary table
- `ap_per_class_*.csv` - Per-class Average Precision

### Visualizations
- `predictions/test/*.jpg` - Images with detection results
- `metrics_plots/ap_per_class_*.png` - Per-class AP bar charts
- `metrics_plots/metrics_comparison.png` - Validation vs Test comparison

## 📚 References

- Faster R-CNN: [Ren et al., 2015](https://arxiv.org/abs/1506.01497)
- PyTorch Vision: [torchvision.models](https://pytorch.org/vision/stable/models.html)
- COCO Evaluation: [COCO Detection Evaluation](https://cocodataset.org/#detection-eval)
