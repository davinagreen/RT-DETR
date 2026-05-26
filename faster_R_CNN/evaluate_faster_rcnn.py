import torch
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
import time
from insect_dataset import InsectDataset
from train_faster_rcnn import get_model, collate_fn
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, roc_auc_score
import json
import csv


def calculate_iou(box1, box2):
    """Calculate IoU between two bounding boxes"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Calculate union
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def match_predictions_to_ground_truth(pred_boxes, pred_labels, gt_boxes, gt_labels, iou_threshold=0.5):
    """Match predictions to ground truth"""
    matched = [False] * len(gt_boxes)
    matches = []
    
    # Sort by confidence
    pred_indices = list(range(len(pred_boxes)))
    
    for pred_idx in pred_indices:
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if matched[gt_idx]:
                continue
            
            # Only match same classes
            if pred_labels[pred_idx] != gt_labels[gt_idx]:
                continue
            
            iou = calculate_iou(pred_boxes[pred_idx], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx != -1:
            matches.append((pred_idx, best_gt_idx, best_iou))
            matched[best_gt_idx] = True
    
    return matches, matched


def calculate_ap_per_class(predictions, ground_truths, class_id, iou_threshold=0.5):
    """Calculate AP per class"""
    # Collect all predictions and ground truths
    pred_boxes_list = []
    pred_scores_list = []
    gt_boxes_list = []
    
    for pred, gt in zip(predictions, ground_truths):
        # Filter out predictions for current class
        class_mask = pred['labels'] == class_id
        if class_mask.any():
            pred_boxes_list.append(pred['boxes'][class_mask].cpu().numpy())
            pred_scores_list.append(pred['scores'][class_mask].cpu().numpy())
        else:
            pred_boxes_list.append(np.array([]).reshape(0, 4))
            pred_scores_list.append(np.array([]))
        
        # Filter out ground truths for current class
        gt_class_mask = gt['labels'] == class_id
        if gt_class_mask.any():
            gt_boxes_list.append(gt['boxes'][gt_class_mask].cpu().numpy())
        else:
            gt_boxes_list.append(np.array([]).reshape(0, 4))
    
    # Collect all predictions and corresponding ground truths
    all_pred_boxes = []
    all_pred_scores = []
    all_gt_boxes = []
    image_indices = []
    
    for img_idx, (pred_boxes, pred_scores, gt_boxes) in enumerate(
        zip(pred_boxes_list, pred_scores_list, gt_boxes_list)
    ):
        for box, score in zip(pred_boxes, pred_scores):
            all_pred_boxes.append(box)
            all_pred_scores.append(score)
            all_gt_boxes.append(gt_boxes)
            image_indices.append(img_idx)
    
    if len(all_pred_boxes) == 0:
        return 0.0
    
    # Sort by confidence
    sorted_indices = np.argsort(all_pred_scores)[::-1]
    
    # Calculate TP and FP
    tp = []
    fp = []
    matched_gt = [set() for _ in range(len(predictions))]
    
    for idx in sorted_indices:
        pred_box = all_pred_boxes[idx]
        img_idx = image_indices[idx]
        gt_boxes = all_gt_boxes[idx]
        
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt[img_idx]:
                continue
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold:
            tp.append(1)
            fp.append(0)
            matched_gt[img_idx].add(best_gt_idx)
        else:
            tp.append(0)
            fp.append(1)
    
    tp = np.array(tp)
    fp = np.array(fp)
    
    # Calculate cumulative TP and FP
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    # Calculate recall and precision
    total_gt = sum(len(gt) for gt in gt_boxes_list)
    if total_gt == 0:
        return 0.0
    
    recalls = tp_cumsum / total_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
    
    # Calculate AP (using 11-point interpolation)
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0
    
    return ap


def evaluate_model(model, data_loader, device, num_classes):
    """Evaluate model"""
    model.eval()
    
    all_predictions = []
    all_ground_truths = []
    
    print('Start evaluation...')
    inference_start_time = time.time()
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = [img.to(device) for img in images]
            
            # Prediction
            predictions = model(images)
            
            # Convert back to CPU and store
            for pred, gt in zip(predictions, targets):
                all_predictions.append({
                    'boxes': pred['boxes'].cpu(),
                    'labels': pred['labels'].cpu(),
                    'scores': pred['scores'].cpu()
                })
                all_ground_truths.append({
                    'boxes': gt['boxes'],
                    'labels': gt['labels']
                })
            
            if (batch_idx + 1) % 50 == 0:
                print(f'Processed {batch_idx+1}/{len(data_loader)} batches')
    
    inference_time = time.time() - inference_start_time
    print(f'Inference completed, time: {inference_time:.2f} seconds')
    
    # Calculate mAP@0.5
    print('Calculate mAP@0.5...')
    aps_50 = []
    for class_id in range(1, num_classes + 1):  # Start from 1, 0 is background
        ap = calculate_ap_per_class(all_predictions, all_ground_truths, class_id, iou_threshold=0.5)
        aps_50.append(ap)
        print(f'Class {class_id-1} AP@0.5: {ap:.4f}')
    
    mean_ap_50 = np.mean(aps_50)
    print(f'mAP@0.5: {mean_ap_50:.4f}')
    
    # Calculate mAP@0.5:0.95 (COCO standard)
    print('Calculate mAP@0.5:0.95 (COCO standard)...')
    iou_thresholds = np.arange(0.5, 1.0, 0.05)  # 0.5, 0.55, 0.60, ..., 0.95
    aps_50_95 = []
    
    for class_id in range(1, num_classes + 1):
        class_aps = []
        for iou_thresh in iou_thresholds:
            ap = calculate_ap_per_class(all_predictions, all_ground_truths, class_id, iou_threshold=iou_thresh)
            class_aps.append(ap)
        mean_class_ap = np.mean(class_aps)
        aps_50_95.append(mean_class_ap)
        print(f'class{class_id-1} AP@0.5:0.95: {mean_class_ap:.4f}')
    
    mean_ap_50_95 = np.mean(aps_50_95)
    print(f'mAP@0.5:0.95: {mean_ap_50_95:.4f}')
    
    # Calculate classification metrics (based on detection results)
    print('Calculate classification metrics...')
    all_pred_labels = []
    all_gt_labels = []
    all_pred_scores = []
    
    for pred, gt in zip(all_predictions, all_ground_truths):
        # For each image, use the highest confidence prediction as the classification result
        if len(pred['scores']) > 0:
            max_idx = torch.argmax(pred['scores'])
            all_pred_labels.append(pred['labels'][max_idx].item() - 1)  # Convert back to 0-based
            all_pred_scores.append(pred['scores'][max_idx].item())
        else:
            all_pred_labels.append(-1)  # No prediction
            all_pred_scores.append(0.0)
        
        # True label (use the first target, if there are multiple, use the first)
        if len(gt['labels']) > 0:
            all_gt_labels.append(gt['labels'][0].item() - 1)  # Convert back to 0-based
        else:
            all_gt_labels.append(-1)
    
    # Filter out invalid labels
    valid_indices = [i for i in range(len(all_gt_labels)) 
                     if all_gt_labels[i] != -1 and all_pred_labels[i] != -1]
    
    if len(valid_indices) > 0:
        valid_pred_labels = [all_pred_labels[i] for i in valid_indices]
        valid_gt_labels = [all_gt_labels[i] for i in valid_indices]
        valid_pred_scores = [all_pred_scores[i] for i in valid_indices]
        
        # Calculate classification metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            valid_gt_labels, valid_pred_labels, average='weighted', zero_division=0
        )
        accuracy = accuracy_score(valid_gt_labels, valid_pred_labels)
        
        # Calculate AUC (need to convert to one-hot encoding)
        try:
            num_classes_for_auc = num_classes
            y_true_onehot = np.zeros((len(valid_gt_labels), num_classes_for_auc))
            y_pred_onehot = np.zeros((len(valid_pred_labels), num_classes_for_auc))
            
            for i, (gt_label, pred_label, score) in enumerate(
                zip(valid_gt_labels, valid_pred_labels, valid_pred_scores)
            ):
                if 0 <= gt_label < num_classes_for_auc:
                    y_true_onehot[i, gt_label] = 1
                if 0 <= pred_label < num_classes_for_auc:
                    y_pred_onehot[i, pred_label] = score
            
            # Calculate AUC for each class and then average
            auc_scores = []
            for class_idx in range(num_classes_for_auc):
                if np.sum(y_true_onehot[:, class_idx]) > 0:
                    try:
                        auc = roc_auc_score(
                            y_true_onehot[:, class_idx],
                            y_pred_onehot[:, class_idx]
                        )
                        auc_scores.append(auc)
                    except:
                        pass
            
            mean_auc = np.mean(auc_scores) if auc_scores else 0.0
        except Exception as e:
            print(f'AUC calculation warning: {e}')
            mean_auc = 0.0
    else:
        precision = recall = f1 = accuracy = mean_auc = 0.0
    
    results = {
        'mAP@0.5': float(mean_ap_50),
        'mAP@0.5:0.95': float(mean_ap_50_95),
        'AP_per_class@0.5': [float(ap) for ap in aps_50],
        'AP_per_class@0.5:0.95': [float(ap) for ap in aps_50_95],
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'accuracy': float(accuracy),
        'auc': float(mean_auc),
        'inference_time': float(inference_time),
        'num_samples': len(all_predictions)
    }
    
    return results


def evaluate():
    """Main evaluation function"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model
    model_path = 'faster_rcnn_final.pth'
    if not Path(model_path).exists():
        print(f'Error: model file not found: {model_path}')
        print('Please run train_faster_rcnn.py to train the model')
        return
    
    # Create dataset to get number of classes
    train_dataset = InsectDataset(
        images_dir='train/images',
        labels_dir='train/labels'
    )
    num_classes = train_dataset.num_classes + 1  # +1 for background
    
    # Create model and load weights
    model = get_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    print(f'Model loaded: {model_path}')
    
    # Evaluate validation set
    print('\nEvaluate validation set...')
    valid_dataset = InsectDataset(
        images_dir='valid/images',
        labels_dir='valid/labels',
        transform=None  # Dataset will handle conversion internally
    )
    # Windows num_workers=0 can avoid multi-process issues
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 2
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    valid_results = evaluate_model(model, valid_loader, device, num_classes)
    
    # Evaluate test set
    print('\nEvaluate test set...')
    test_dataset = InsectDataset(
        images_dir='test/images',
        labels_dir='test/labels',
        transform=None  # Dataset will handle conversion internally
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    test_results = evaluate_model(model, test_loader, device, num_classes)
    
    # Print results
    print('\n' + '='*60)
    print('Evaluation results')
    print('='*60)
    print('\nValidation set results:')
    print(f'  mAP@0.5: {valid_results["mAP@0.5"]:.4f}')
    print(f'  mAP@0.5:0.95: {valid_results["mAP@0.5:0.95"]:.4f}')
    print(f'  Precision: {valid_results["precision"]:.4f}')
    print(f'  Recall: {valid_results["recall"]:.4f}')
    print(f'  F1 Score: {valid_results["f1_score"]:.4f}')
    print(f'  Accuracy: {valid_results["accuracy"]:.4f}')
    print(f'  AUC: {valid_results["auc"]:.4f}')
    print(f'  Inference time: {valid_results["inference_time"]:.2f} seconds')
    
    print('\nTest set results:')
    print(f'  mAP@0.5: {test_results["mAP@0.5"]:.4f}')
    print(f'  mAP@0.5:0.95: {test_results["mAP@0.5:0.95"]:.4f}')
    print(f'  Precision: {test_results["precision"]:.4f}')
    print(f'  Recall: {test_results["recall"]:.4f}')
    print(f'  F1 Score: {test_results["f1_score"]:.4f}')
    print(f'  Accuracy: {test_results["accuracy"]:.4f}')
    print(f'  AUC: {test_results["auc"]:.4f}')
    print(f'  Inference time: {test_results["inference_time"]:.2f} seconds')
    print('='*60)
    
    # Save results to JSON
    all_results = {
        'validation': valid_results,
        'test': test_results
    }
    
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print('\nResults saved to: evaluation_results.json')
    
    # Append: save as CSV (overview)
    try:
        with open('evaluation_summary.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['split', 'mAP@0.5', 'mAP@0.5:0.95', 'precision', 'recall', 'f1_score', 'accuracy', 'auc', 'inference_time', 'num_samples'])
            v = valid_results
            writer.writerow(['validation', v['mAP@0.5'], v['mAP@0.5:0.95'], v['precision'], v['recall'], v['f1_score'], v['accuracy'], v['auc'], v['inference_time'], v['num_samples']])
            t = test_results
            writer.writerow(['test', t['mAP@0.5'], t['mAP@0.5:0.95'], t['precision'], t['recall'], t['f1_score'], t['accuracy'], t['auc'], t['inference_time'], t['num_samples']])
        print('CSV overview saved to: evaluation_summary.csv')
    except Exception as e:
        print(f'Failed to write evaluation_summary.csv: {e}')
    
    # Append: save each class AP as CSV
    try:
        with open('ap_per_class_valid@0.5.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['class_index', 'AP@0.5'])
            for idx, ap in enumerate(valid_results['AP_per_class@0.5']):
                writer.writerow([idx, ap])
        with open('ap_per_class_test@0.5.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['class_index', 'AP@0.5'])
            for idx, ap in enumerate(test_results['AP_per_class@0.5']):
                writer.writerow([idx, ap])
        with open('ap_per_class_valid@0.5:0.95.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['class_index', 'AP@0.5:0.95'])
            for idx, ap in enumerate(valid_results['AP_per_class@0.5:0.95']):
                writer.writerow([idx, ap])
        with open('ap_per_class_test@0.5:0.95.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['class_index', 'AP@0.5:0.95'])
            for idx, ap in enumerate(test_results['AP_per_class@0.5:0.95']):
                writer.writerow([idx, ap])
        print('Each class AP CSV saved to: ap_per_class_*@0.5.csv, ap_per_class_*@0.5:0.95.csv')
    except Exception as e:
        print(f'Failed to write each class AP CSV: {e}')
    
    return all_results


if __name__ == '__main__':
    results = evaluate()

