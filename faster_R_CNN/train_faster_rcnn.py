import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import time
from pathlib import Path
from insect_dataset import InsectDataset


def collate_fn(batch):
    """Custom collate function to handle different number of targets"""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def get_model(num_classes):
    """Create a Faster R-CNN model"""
    # Load the pre-trained Faster R-CNN model
    model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
    
    # Replace the classifier head to adapt to our number of classes
    # num_classes = 12 insect classes + 1 background class
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward propagation
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward propagation
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        total_loss += losses.item()
        num_batches += 1
        
        if (batch_idx + 1) % 10 == 0:
            print(f'Epoch [{epoch}], Batch [{batch_idx+1}/{len(data_loader)}], '
                  f'Loss: {losses.item():.4f}')
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def train():
    """Main training function"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Use the equipment: {device}')
    
    # Dataset path
    train_images_dir = Path('train/images')
    train_labels_dir = Path('train/labels')
    preprocessed_dir = Path('output')  # Preprocessed images
    
    # Create dataset
    print('Loading training dataset...')
    train_dataset = InsectDataset(
        images_dir=train_images_dir,
        labels_dir=train_labels_dir,
        transform=None,
        use_preprocessed=True,
        preprocessed_dir=preprocessed_dir
    )

    print(f'Training set size: {len(train_dataset)}')
    print(f'Number of classes: {train_dataset.num_classes}')
    
    # Create data loader
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 2
    
    train_loader = DataLoader(
        train_dataset,
        batch_size = 4,  # Faster R-CNN usually uses a smaller batch size
        shuffle = True,
        num_workers = num_workers,
        collate_fn = collate_fn
    )
    
    # Create model
    num_classes = train_dataset.num_classes + 1  # +1 for background
    model = get_model(num_classes)
    model.to(device)
    
    # ==================== Optimizer configuration ====================
    # Optimizer: 'SGD', 'Adam'
    OPTIMIZER_TYPE = 'SGD'  # Modify here to switch optimizer
    
    # Learning rate configuration
    LEARNING_RATE = 0.01  # SGD recommended: 0.001-0.01, Adam recommended: 0.0001-0.001
    
    params = [p for p in model.parameters() if p.requires_grad]
    
    if OPTIMIZER_TYPE == 'SGD':
        optimizer = optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)
        print(f'Optimizer: SGD (lr={LEARNING_RATE}, momentum=0.9, weight_decay=0.0005)')
    elif OPTIMIZER_TYPE == 'Adam':
        optimizer = optim.Adam(params, lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=0.0005)
        print(f'Optimizer: Adam (lr={LEARNING_RATE}, betas=(0.9, 0.999), weight_decay=0.0005)')
    else:
        optimizer = optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)
        print(f'Optimizer: SGD (default, lr={LEARNING_RATE})')
    
    # ==================== Learning rate scheduler configuration ====================
    # Optional scheduler: 'StepLR', 'CosineAnnealingLR', 'ReduceLROnPlateau'
    LR_SCHEDULER_TYPE = 'CosineAnnealingLR'  # Modify here to switch scheduler
    
    # Training parameters
    num_epochs = 10
    
    if LR_SCHEDULER_TYPE == 'StepLR':
        # Each step_size epochs reduce learning rate
        step_size = 3
        gamma = 0.1  # Learning rate decay factor
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        print(f'Learning rate scheduler: StepLR (step_size={step_size}, gamma={gamma})')
    elif LR_SCHEDULER_TYPE == 'CosineAnnealingLR':
        # Cosine annealing scheduler
        T_max = num_epochs  # Period length
        eta_min = 0  # Minimum learning rate
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        print(f'Learning rate scheduler: CosineAnnealingLR (T_max={T_max}, eta_min={eta_min})')
    elif LR_SCHEDULER_TYPE == 'ReduceLROnPlateau':
        # Automatically reduce learning rate based on validation loss
        mode = 'min'  # 'min' when loss decreases, reduce learning rate
        factor = 0.5  # Learning rate decay factor
        patience = 3  # Wait for patience epochs without improvement to reduce learning rate
        min_lr = 1e-6  # Minimum learning rate
        lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, min_lr=min_lr
        )
        print(f'Learning rate scheduler: ReduceLROnPlateau (mode={mode}, factor={factor}, patience={patience})')
    else:
        # Default using StepLR
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
        print(f'Learning rate scheduler: StepLR (default)')
    
    print(f'Start training, total {num_epochs} epochs...')
    
    # Record training time
    total_train_time = 0.0
    
    # Training loop
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        print(f'\n{"="*60}')
        print(f'Epoch {epoch+1}/{num_epochs}')
        print(f'{"="*60}')
        
        avg_loss = train_one_epoch(model, optimizer, train_loader, device, epoch+1)
        
        # Update learning rate (based on scheduler type)
        if LR_SCHEDULER_TYPE == 'ReduceLROnPlateau':
            # ReduceLROnPlateau needs to pass in validation loss, here using training loss
            lr_scheduler.step(avg_loss)
        else:
            lr_scheduler.step()
        
        # Print current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Current learning rate: {current_lr:.6f}')
        
        epoch_time = time.time() - epoch_start_time
        total_train_time += epoch_time
        
        print(f'Epoch {epoch+1} completed - average loss: {avg_loss:.4f}, '
              f'time: {epoch_time:.2f} seconds')
        
        # Save checkpoint
        if (epoch + 1) % 2 == 0:
            checkpoint_path = f'faster_rcnn_checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f'Checkpoint saved: {checkpoint_path}')
    
    # Save final model
    final_model_path = 'faster_rcnn_final.pth'
    torch.save(model.state_dict(), final_model_path)
    print(f'\nFinal model saved: {final_model_path}')
    print(f'Total training time: {total_train_time:.2f} seconds ({total_train_time/60:.2f} minutes)')
    
    return model, total_train_time


if __name__ == '__main__':
    model, train_time = train()
    print(f'\nTraining completed! Total training time: {train_time:.2f} seconds')

