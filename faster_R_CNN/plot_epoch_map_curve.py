from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from insect_dataset import InsectDataset
from train_faster_rcnn import get_model, collate_fn
from evaluate_faster_rcnn import evaluate_model
import re


def extract_epoch_from_checkpoint(checkpoint_path: Path) -> int:
    """Extract epoch number from checkpoint filename."""
    match = re.search(r'epoch_(\d+)', checkpoint_path.name)
    if match:
        return int(match.group(1))
    return 0


def evaluate_checkpoints(base_dir: Path, split: str = "test"):
    """Evaluate all checkpoints and return epoch-mAP pairs."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create dataset to get number of classes
    train_dataset = InsectDataset(
        images_dir='train/images',
        labels_dir='train/labels'
    )
    num_classes = train_dataset.num_classes + 1  # +1 for background
    
    # Find all checkpoint files
    checkpoint_files = sorted(
        base_dir.glob("faster_rcnn_checkpoint_epoch_*.pth"),
        key=extract_epoch_from_checkpoint
    )
    
    if not checkpoint_files:
        print(f"No checkpoint files found in {base_dir}")
        return [], []
    
    print(f"Found {len(checkpoint_files)} checkpoint files")
    
    # Create data loader for evaluation
    if split == "test":
        eval_dataset = InsectDataset(
            images_dir='test/images',
            labels_dir='test/labels',
            transform=None
        )
    else:
        eval_dataset = InsectDataset(
            images_dir='valid/images',
            labels_dir='valid/labels',
            transform=None
        )
    
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 2
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    epochs = []
    map_values = []
    
    for checkpoint_path in checkpoint_files:
        epoch = extract_epoch_from_checkpoint(checkpoint_path)
        print(f"\nEvaluating epoch {epoch}...")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Create model and load weights
        model = get_model(num_classes)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        
        # Evaluate
        results = evaluate_model(model, eval_loader, device, num_classes)
        map_50_95 = results['mAP@0.5:0.95']
        
        epochs.append(epoch)
        map_values.append(map_50_95)
        
        print(f"Epoch {epoch}: mAP@0.5:0.95 = {map_50_95:.4f}")
    
    return epochs, map_values


def plot_epoch_map_curve(epochs: list[int], map_values: list[float], out_path: Path, 
                         model_name: str = "Faster R-CNN", split: str = "test"):
    """Plot mAP@0.5:0.95 vs epoch curve."""
    if not epochs or not map_values:
        print("No data to plot")
        return
    
    epochs = np.array(epochs)
    map_values = np.array(map_values)
    
    # Fixed y-axis range: 0.2 to 0.4
    y_lim = (0.2, 0.4)
    y_ticks = [0.2, 0.25, 0.3, 0.35, 0.4]
    
    plt.figure(figsize=(3.2, 4.5), dpi=300)
    plt.plot(epochs, map_values, marker="o", color="#1f77b4", linewidth=1.5, markersize=6)
    
    # Simple smooth line using moving average
    if len(map_values) > 2:
        window = min(3, len(map_values))
        pad = window // 2
        padded = np.pad(map_values, (pad, pad), mode="edge")
        kernel = np.ones(window) / window
        smooth = np.convolve(padded, kernel, mode="valid")
        plt.plot(epochs, smooth, linestyle="--", color="#ff7f0e", linewidth=1.2, alpha=0.7)
    
    plt.xlabel(model_name)
    plt.ylabel("mAP@0.5:0.95")
    plt.title("metrics/mAP50-95(B)")
    plt.grid(alpha=0.2, linestyle="--")
    plt.ylim(y_lim)
    plt.yticks(y_ticks)
    if len(epochs) > 0:
        plt.xticks(epochs, [str(e) for e in epochs])
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {out_path}")


def main():
    base_dir = Path("SGDCosineAnnealingLR")
    if not base_dir.exists():
        print(f"Directory {base_dir} not found")
        return
    
    # Evaluate test set
    print("Evaluating checkpoints on test set...")
    epochs, map_values = evaluate_checkpoints(base_dir, split="test")
    
    if epochs and map_values:
        out_path = base_dir / "metrics_plots" / "map50_95_epoch_curve.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Extract model name from directory
        model_name = "Faster R-CNN"
        plot_epoch_map_curve(epochs, map_values, out_path, model_name=model_name, split="test")
    else:
        print("Failed to evaluate checkpoints")


if __name__ == "__main__":
    main()

