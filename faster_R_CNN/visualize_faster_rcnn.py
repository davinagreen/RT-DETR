from pathlib import Path
import time
import cv2
import torch
import numpy as np
from insect_dataset import InsectDataset
from train_faster_rcnn import get_model


def tensor_to_bgr_image(image_tensor: torch.Tensor) -> np.ndarray:
    """
    Convert the [C,H,W] Tensor (with values ranging from 0 to 1) to an OpenCV BGR uint8 image
    """
    image_np = image_tensor.detach().cpu().numpy()
    image_np = np.transpose(image_np, (1, 2, 0))  # HWC, RGB
    image_np = (image_np * 255.0).clip(0, 255).astype(np.uint8)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    return image_np


def draw_detections(img_bgr: np.ndarray, boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray,
                    class_names: list, score_thresh: float = 0.5) -> np.ndarray:
    """
    Draw detection boxes on the image
    """
    out = img_bgr.copy()
    for box, lab, sc in zip(boxes, labels, scores):
        if sc < score_thresh:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        class_idx = int(lab) - 1  # The prediction labels start from 1 and are converted to 0-based indexing.
        class_text = class_names[class_idx] if 0 <= class_idx < len(class_names) else str(class_idx)
        color = (0, 200, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label_text = f"{class_text} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)
        cv2.putText(out, label_text, (x1 + 1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def visualize_split(split: str = "test",
                    model_path: str = "faster_rcnn_final.pth",
                    output_base: str = "predictions",
                    max_images: int | None = None,
                    score_thresh: float = 0.5) -> str:
    """
    Perform batch visualization of the specified data partitions (train/valid/test)
Return the output directory path
    """
    assert split in {"train", "valid", "test"}, "split must train/valid/test one of them"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Use the equipment: {device}")

    # Build the dataset to get the number of classes and file names
    dataset = InsectDataset(
        images_dir=Path(split) / "images",
        labels_dir=Path(split) / "labels",
        transform=None
    )
    num_classes = dataset.num_classes + 1

    # Load the model
    if not Path(model_path).exists():
        raise FileNotFoundError(f"The model file was not found: {model_path}")
    model = get_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Output directory
    out_dir = Path(output_base) / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Inference and visualization
    start = time.time()
    total = len(dataset) if max_images is None else min(max_images, len(dataset))
    print(f"Start visualizing {split} set, total {total} images, threshold: {score_thresh}")

    with torch.no_grad():
        for idx in range(total):
            image_tensor, _ = dataset[idx]  # [C,H,W] tensor
            pred = model([image_tensor.to(device)])[0]

            boxes = pred["boxes"].detach().cpu().numpy()
            labels = pred["labels"].detach().cpu().numpy()
            scores = pred["scores"].detach().cpu().numpy()

            img_bgr = tensor_to_bgr_image(image_tensor)
            vis = draw_detections(img_bgr, boxes, labels, scores, dataset.classes, score_thresh)

            out_path = out_dir / dataset.image_files[idx].name
            cv2.imwrite(str(out_path), vis)

            if (idx + 1) % 50 == 0 or (idx + 1) == total:
                print(f"[{idx + 1}/{total}] Saved: {out_path.name}")

    elapsed = time.time() - start
    print(f"Visualization completed, time: {elapsed:.2f} seconds; output directory: {out_dir}")
    return str(out_dir)


if __name__ == "__main__":
    # Default visualization of the test set, processing up to 100 images
    visualize_split(split="test", model_path="faster_rcnn_final.pth", output_base="predictions",
                    max_images=100, score_thresh=0.5)


