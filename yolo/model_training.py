from ultralytics import YOLO
import numpy as np
from pathlib import Path
import sys
parent_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(parent_dir))
# from data_preprocess.data_preprocess import batch_preprocess


data_path = '../../../../../raw_data/data.yaml'

# load a model
model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

# train the model
results = model.train(data = data_path, epochs = 5, imgsz = 640, batch = 100, name = 'yolov8n', device="cpu")  # train the model