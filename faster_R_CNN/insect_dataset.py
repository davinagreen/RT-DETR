import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pathlib import Path


class InsectDataset(Dataset):
    """Insect detection dataset class"""
    
    def __init__(self, images_dir, labels_dir, transform=None, use_preprocessed=False, preprocessed_dir=None):
        """
        Args:
            images_dir: image folder path
            labels_dir: label folder path
            transform: image transformation
            use_preprocessed: whether to use preprocessed images
            preprocessed_dir: preprocessed image folder path
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform = transform
        self.use_preprocessed = use_preprocessed
        self.preprocessed_dir = Path(preprocessed_dir) if preprocessed_dir else None
        
        # Get all image files
        self.image_files = sorted(list(self.images_dir.glob("*.jpg")))
        
        # 12 insect classes (AgroPest-12)
        self.classes = [
            'ants', 'bees', 'beetles', 'caterpillar', 'earthworms',
            'earwigs', 'grasshoppers', 'moths', 'slugs', 'snails',
            'wasps', 'weevils'
        ]
        self.num_classes = len(self.classes)
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        if self.use_preprocessed and self.preprocessed_dir:
            img_path = self.preprocessed_dir / self.image_files[idx].name
            if not img_path.exists():
                img_path = self.image_files[idx]
        else:
            img_path = self.image_files[idx]
        
        image = Image.open(img_path).convert('RGB')
        img_width, img_height = image.size
        
        # Load label
        label_path = self.labels_dir / (self.image_files[idx].stem + '.txt')
        
        boxes = []
        labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # Convert to absolute coordinates (x_min, y_min, x_max, y_max)
                            x_min = (x_center - width / 2) * img_width
                            y_min = (y_center - height / 2) * img_height
                            x_max = (x_center + width / 2) * img_width
                            y_max = (y_center + height / 2) * img_height
                            
                            # Ensure coordinates are within image range
                            x_min = max(0, min(x_min, img_width))
                            y_min = max(0, min(y_min, img_height))
                            x_max = max(0, min(x_max, img_width))
                            y_max = max(0, min(y_max, img_height))
                            
                            # Ensure box is valid
                            if x_max > x_min and y_max > y_min:
                                boxes.append([x_min, y_min, x_max, y_max])
                                # Faster R-CNN needs classes to start from 1 (0 is background)
                                labels.append(class_id + 1)
        
        # Convert to tensor
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        
        # If there are no targets, create empty tensors
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        
        target = {
            'boxes': boxes,
            'labels': labels,
        }
        
        # Apply transformation
        if self.transform:
            # transform should process PIL Image and return tensor
            image = self.transform(image)
        else:
            # If there is no transform, manually convert to tensor
            from torchvision import transforms
            image = transforms.ToTensor()(image)
        
        return image, target
    
    def get_class_name(self, class_id):
        """Get class name by class ID"""
        if 0 <= class_id < len(self.classes):
            return self.classes[class_id]
        return 'unknown'

