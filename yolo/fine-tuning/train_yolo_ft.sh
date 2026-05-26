#!/bin/bash
# YOLOv8 Fine-tune Training (Linux)

export KMP_DUPLICATE_LIB_OK=TRUE

# ---------------------------
# First training (head freeze)
# yolo detect train \
#   data=../../../preprocessed_data/data.yaml \
#   model=yolov8n.pt \
#   epochs=20 \
#   batch=8 \
#   imgsz=640 \
#   lr0=0.003 \
#   optimizer=SGD \
#   freeze=10 \
#   device=0 \
#   hsv_h=0.02 \
#   hsv_s=0.8 \
#   hsv_v=0.5 \
#   augment=True \
#   name=ft_head_freeze \
#   project=/root/autodl-tmp/COMP9517_project/preprocessed_data/runs \
#   exist_ok=True &

# ---------------------------
# Second training (finetune + augment)
# yolo detect train \
#   data=../../../preprocessed_data/data.yaml \
#   model=yolov8n.pt \
#   epochs=10 \
#   batch=110 \
#   imgsz=640 \
#   lr0=0.003 \
#   optimizer=AdamW \
#   freeze=10 \
#   augment=True \
#   patience=10 \
#   device=0 \
#   name=ft_head_finetune_aug \
#   project=/root/autodl-tmp/COMP9517_project/preprocessed_data/runs \
#   exist_ok=True &

# ---------------------------
# Third training (finetune + augment)
# Logging results to /root/autodl-tmp/COMP9517_project/yolo/fine-tuning/runs/detect/train3
# yolo train \
#   data=../../../preprocessed_data/data.yaml \
#   model=yolov8m.pt \
#   imgsz=640 \
#   epochs=200 \
#   lr0=0.003 \
#   lrf=0.01 \
#   fliplr=0.5 \
#   hsv_h=0.015 \
#   hsv_s=0.7 \
#   hsv_v=0.4 \
#   mixup=0.1 \
#   mosaic=1.0 \
#   scale=0.5 \
#   degrees=5 \
#   shear=2 \
#   perspective=0.0005 \
#   box=0.1 \
#   cls=0.4 \
#   dfl=1.0 \
#   iou=0.8 \
#   multi_scale=True
#   name=ft_epoch200 \
#   project=/root/autodl-tmp/COMP9517_project/yolo/fine-tuning/ft_epoch200 \

# ---------------------------
# Fourth training (finetune + augment)
# Logging results to /root/autodl-tmp/COMP9517_project/yolo/fine-tuning/runs/detect/train4
# yolo train \
#     data=../../../preprocessed_data/data.yaml \
#     epochs=150 \
#     imgsz=640 \
#     batch=16 \
#     lr0=0.001 \
#     lrf=0.01 \
#     momentum=0.937 \
#     weight_decay=0.0005 \
#     warmup_epochs=3 \
#     patience=30 \
#     mosaic=0.7 \
#     mixup=0.15 \
#     hsv_h=0.015 \
#     hsv_s=0.7 \
#     hsv_v=0.4 \
#     fliplr=0.5 \
#     flipud=0.1 \
#     degrees=10 \
#     translate=0.1 \
#     scale=0.5 \
#     shear=2.0 \
#     close_mosaic=10 \
#     amp=True \
#     cache=False \
#     name="yolo11m_finetune" \
#     project=/root/autodl-tmp/COMP9517_project/yolo/fine-tuning/ft_epoch150 \

yolo detect predict \
  model=../ft_epoch200/weights/best.pt \
  source=../../../model_comparison \
  save=True \
  save_txt=True \
  imgsz=640 \
  conf=0.25 \
  name=pred_results

wait
echo "Both trainings started. Results will be saved in the runs folder."
