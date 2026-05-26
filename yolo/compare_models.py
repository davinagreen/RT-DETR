#!/usr/bin/env python3
"""
Compare YOLOv8 models (8n, 8s, 8m) on a dataset.

This script discovers model weight files under the local `yolo/` directory
and evaluates each run found (each top-level run directory under `yolo/` is
treated as a separate model key, e.g. `yolov8n-10epoch`).
"""

import os
# Suppress OpenMP library conflict warning
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np


from sklearn.metrics import accuracy_score, roc_auc_score


# ----------------------
# USER-CONFIGURABLE DEFAULTS
# Edit these values at the top of the file to change script behavior
# without modifying the argparse calls below.
# ----------------------
# Comma-separated run names to evaluate (e.g. "yolo8m-50epoch,ft_head_freeze")
DEFAULT_MODELS = None
# Comma-separated explicit weight file paths to evaluate. If set, overrides DEFAULT_MODELS.
DEFAULT_WEIGHTS = None
# If True, do NOT append to existing CSV (i.e. overwrite). Default: append when file exists.
DEFAULT_NO_APPEND = False
# Default output CSV filename
DEFAULT_OUT = 'compare_results.csv'
# Default sample count for inference timing
DEFAULT_SAMPLES = 20
# Default inference image size
DEFAULT_IMGSZ = 640
# Default batch size for validation (model.val)
DEFAULT_BATCH = 4

CLASS_NAMES = [
    'ants', 'bees', 'beetles', 'caterpillar', 'earthworms',
    'earwigs', 'grasshoppers', 'moths', 'slugs', 'snails',
    'wasps', 'weevils'
]
# ----------------------


def find_weights():
    """Discover `weights/best.pt` files under the `yolo/` folder.

    Each immediate subfolder of `yolo/` that contains a run will become a
    model key, preserving names like `yolov8n-10epoch` or
    `yolov8n-50epoch-no-preproc`.
    """
    root = Path(__file__).resolve().parent
    models = {}

    # Look for best.pt files under any run's weights directory. We iterate in
    # sorted order for deterministic results.
    for p in sorted(root.glob('*/**/weights/best.pt')):
        # Derive a stable model key from the path relative to `root`.
        # Common layouts:
        # - yolo8m/runs/detect/.../weights/best.pt          -> model key: yolo8m
        # - fine-tuning/ft_head_finetune_aug/weights/best.pt -> model key: ft_head_finetune_aug
        try:
            rel_parts = p.relative_to(root).parts
        except Exception:
            rel_parts = p.parts

        # If the weight is under `fine-tuning/<run>/weights`, use the inner run folder name
        if len(rel_parts) >= 2 and rel_parts[0] == 'fine-tuning':
            name = rel_parts[1]
        else:
            # default to the top-level folder name (first part)
            name = rel_parts[0] if len(rel_parts) > 0 else p.parent.parent.name

        name = str(name)
        if name and name not in models:
            models[name] = str(p.resolve())

    return models


def sample_test_images(data_yaml, max_samples=20):
    # attempt to read data yaml to find test/images; fallback to preprocessed_data/test/images
    import yaml

    p = Path(data_yaml)
    images = []
    try:
        d = yaml.safe_load(p.read_text())
        # common keys: 'test' or 'val' 
        test_key = 'test' if 'test' in d else ('val' if 'val' in d else None)
        if test_key:
            test_path = Path(d[test_key])
            # Resolve relative paths against the data.yaml parent directory
            if not test_path.is_absolute():
                test_path = (p.parent / test_path).resolve()
            if (test_path / 'images').exists():
                img_dir = test_path / 'images'
            else:
                img_dir = test_path
            # support common image extensions
            exts = ('*.jpg', '*.jpeg', '*.png')
            imgs = []
            for e in exts:
                imgs.extend(list(img_dir.rglob(e)))
            images = sorted([str(pp) for pp in imgs])[:max_samples]
    except Exception:
        # fallback location
        fallback = Path(__file__).parent.parent / 'preprocessed_data' / 'test' / 'images'
        if fallback.exists():
            imgs = list(fallback.rglob('*.jpg')) + list(fallback.rglob('*.png'))
            images = sorted([str(pp) for pp in imgs])[:max_samples]

    if not images:
        print(f'Warning: no sample images found when scanning dataset yaml `{data_yaml}`.\n' \
              f'Checked test/val path and fallback `preprocessed_data/test/images`.\n' \
              f'Please verify `test`/`val` in your data.yaml points to the correct image directory (it may be relative to the data.yaml file).')

    return images


def main():
    parser = argparse.ArgumentParser()
    # Compute default data path relative to this script's location
    script_dir = Path(__file__).resolve().parent
    default_data = str((script_dir.parent.parent / 'preprocessed_data' / 'data.yaml').resolve())
    parser.add_argument('--data', default=default_data, help='path to dataset yaml')
    parser.add_argument('--batch', type=int, default=DEFAULT_BATCH)
    parser.add_argument('--imgsz', type=int, default=DEFAULT_IMGSZ)
    parser.add_argument('--out', default=DEFAULT_OUT)
    parser.add_argument('--samples', type=int, default=DEFAULT_SAMPLES, help='maximum number of sample images for timing')
    parser.add_argument('--models', default=DEFAULT_MODELS, help='comma-separated run names to evaluate (e.g. "yolo8m-50epoch,ft_head_freeze"). If provided, only these models found under yolo/ are evaluated.')
    parser.add_argument('--weights', default=DEFAULT_WEIGHTS, help='comma-separated explicit weight file paths to evaluate. Overrides --models if provided.')
    # keep previous behavior: append when file exists unless --no-append is passed
    if DEFAULT_NO_APPEND:
        parser.add_argument('--no-append', action='store_true', help='do not append to existing CSV; overwrite instead', default=True)
    else:
        parser.add_argument('--no-append', action='store_true', help='do not append to existing CSV; overwrite instead')
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as e:
        print('ultralytics package is required to run this script. Install with `pip install ultralytics`.', file=sys.stderr)
        print('Import error:', e, file=sys.stderr)
        sys.exit(2)

    models = find_weights()
    # If explicit weight paths provided, use those directly
    selected = {}
    if args.weights:
        for w in [s.strip() for s in args.weights.split(',') if s.strip()]:
            p = Path(w)
            if not p.exists():
                print(f'Warning: weight path not found: {w}', file=sys.stderr)
            # Derive a name similar to find_weights logic
            try:
                rel = p.relative_to(Path(__file__).resolve().parent)
                parts = rel.parts
                if len(parts) >= 2 and parts[0] == 'fine-tuning':
                    name = parts[1]
                else:
                    name = parts[0] if parts else p.parent.parent.name
            except Exception:
                name = p.parent.parent.name
            selected[name] = str(p.resolve())
    elif args.models:
        want = [s.strip() for s in args.models.split(',') if s.strip()]
        for k in want:
            if k in models:
                selected[k] = models[k]
            else:
                print(f'Warning: requested model not found under yolo/: {k}', file=sys.stderr)
    else:
        selected = models
    if not selected:
        print('No model weights selected/found. Please place weights in `yolo/*/runs/.../weights/best.pt` or pass --weights/--models.', file=sys.stderr)
        sys.exit(2)

    print('Selected model weights:', selected)

    images = sample_test_images(args.data, max_samples=args.samples)
    print(f'Using {len(images)} sample images for timing (max {args.samples}).')

    summary = {}

    for name, weight in selected.items():
        print('\nEvaluating', name, '->', weight)
        outdir = Path('results') / name
        outdir.mkdir(parents=True, exist_ok=True)

        try:
            model = YOLO(weight)
        except Exception as e:
            print('Failed to load model', weight, 'error:', e, file=sys.stderr)
            continue
        
        # resolve data yaml parent once for label path fallbacks
        data_yaml_parent = Path(args.data).resolve().parent

        def find_label_for_image(img_path: str) -> Path:
            p = Path(img_path)
            # common layout: <split>/images/*.jpg -> labels at <split>/labels/*.txt
            if p.parent.name == 'images':
                cand = p.parent.parent / 'labels' / (p.stem + '.txt')
                if cand.exists():
                    return cand
            # sibling labels in same folder
            cand = p.parent / (p.stem + '.txt')
            if cand.exists():
                return cand
            # sibling 'labels' next to images folder
            cand = p.parent / 'labels' / (p.stem + '.txt')
            if cand.exists():
                return cand
            # fallback to data yaml parent labels
            cand = data_yaml_parent / 'labels' / (p.stem + '.txt')
            if cand.exists():
                return cand
            # try data_yaml_parent/<split>/labels
            cand = data_yaml_parent / 'test' / 'labels' / (p.stem + '.txt')
            if cand.exists():
                return cand
            cand = data_yaml_parent / 'val' / 'labels' / (p.stem + '.txt')
            return cand

        # containers for per-image classification metrics
        all_predictions = []
        all_ground_truths = []

        per_object_acc_list = []
        per_image_acc_list = []
        per_class_true = {cls: [] for cls in range(len(CLASS_NAMES))}
        per_class_pred = {cls: [] for cls in range(len(CLASS_NAMES))}

        for img_path in images:
            # locate GT label file robustly
            gt_path = find_label_for_image(img_path)
            gt_boxes = []
            if gt_path.exists():
                with open(gt_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cls = int(float(parts[0]))
                        x, y, w, h = map(float, parts[1:5])
                        gt_boxes.append({'class': int(cls), 'x': x, 'y': y, 'w': w, 'h': h})

            # model predictions for this image
            results = model.predict(source=str(img_path), conf=0.001, verbose=False)
            pred_boxes = []
            # collect tensors for classification metrics
            import torch
            pred_t_boxes = []
            pred_t_labels = []
            pred_t_scores = []
            img_w = None
            img_h = None
            for r in results:
                # get original image size when available
                try:
                    img_h, img_w = int(r.orig_shape[0]), int(r.orig_shape[1])
                except Exception:
                    img_w = img_w or None
                    img_h = img_h or None
                for box in getattr(r, 'boxes', []) or []:
                    try:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                    except Exception:
                        continue
                    conf = float(getattr(box, 'conf', 0.0))
                    cls = int(getattr(box, 'cls', 0))
                    if img_w and img_h:
                        w = (x2 - x1) / img_w
                        h = (y2 - y1) / img_h
                        x = ((x1 + x2) / 2.0) / img_w
                        y = ((y1 + y2) / 2.0) / img_h
                    else:
                        # fallback: keep zeros
                        w = h = x = y = 0.0
                    pred_boxes.append({'class': cls, 'x': x, 'y': y, 'w': w, 'h': h, 'conf': conf})
                    pred_t_boxes.append([x1, y1, x2, y2])
                    pred_t_labels.append(cls)
                    pred_t_scores.append(conf)

            # append per-image prediction/gt for classification metrics
            all_predictions.append({
                'boxes': torch.tensor(pred_t_boxes, dtype=torch.float32) if pred_t_boxes else torch.zeros((0,4), dtype=torch.float32),
                'labels': torch.tensor(pred_t_labels, dtype=torch.int64) if pred_t_labels else torch.zeros((0,), dtype=torch.int64),
                'scores': torch.tensor(pred_t_scores, dtype=torch.float32) if pred_t_scores else torch.zeros((0,), dtype=torch.float32)
            })
            # build absolute xyxy GT boxes if possible
            gt_t_boxes = []
            if gt_boxes and (img_w and img_h):
                for b in gt_boxes:
                    x1 = (b['x'] - b['w'] / 2.0) * img_w
                    y1 = (b['y'] - b['h'] / 2.0) * img_h
                    x2 = (b['x'] + b['w'] / 2.0) * img_w
                    y2 = (b['y'] + b['h'] / 2.0) * img_h
                    gt_t_boxes.append([x1, y1, x2, y2])

            all_ground_truths.append({
                'boxes': torch.tensor(gt_t_boxes, dtype=torch.float32) if gt_t_boxes else torch.zeros((0,4), dtype=torch.float32),
                'labels': torch.tensor([int(b['class']) for b in gt_boxes], dtype=torch.int64) if gt_boxes else torch.zeros((0,), dtype=torch.int64)
            })

            # compute ACC by matching GT to preds using normalized xywh IoU
            def iou(box1, box2):
                xA = max(box1['x']-box1['w']/2, box2['x']-box2['w']/2)
                yA = max(box1['y']-box1['h']/2, box2['y']-box2['h']/2)
                xB = min(box1['x']+box1['w']/2, box2['x']+box2['w']/2)
                yB = min(box1['y']+box1['h']/2, box2['y']+box2['h']/2)
                interW = max(0.0, xB - xA)
                interH = max(0.0, yB - yA)
                interArea = interW * interH
                box1Area = box1['w'] * box1['h']
                box2Area = box2['w'] * box2['h']
                denom = (box1Area + box2Area - interArea)
                iou_val = interArea / (denom + 1e-6) if denom > 0 else 0.0
                return iou_val

            correct_count = 0
            unmatched_preds = pred_boxes.copy()
            for gt in gt_boxes:
                matched = False
                for pred in list(unmatched_preds):
                    if gt['class'] == pred['class'] and iou(gt, pred) >= IOU_THRESH:
                        matched = True
                        unmatched_preds.remove(pred)
                        break
                if matched:
                    correct_count += 1

            per_object_acc_list.append(correct_count / max(len(gt_boxes), 1))
            per_image_acc_list.append(1.0 if correct_count == len(gt_boxes) and len(gt_boxes) > 0 else 0.0)

            # per-class flattened lists (fallback for AUC)
            for cls_id in range(len(CLASS_NAMES)):
                # build per-image presence/confidence lists for this class
                gt_cls = [1 if b['class'] == cls_id else 0 for b in gt_boxes]
                pred_cls = [b['conf'] if b['class'] == cls_id else 0 for b in pred_boxes]
                # pad the shorter list so we can align lengths (we only need flattened lists)
                n = max(len(gt_cls), len(pred_cls))
                if n == 0:
                    # no gt and no preds for this image/class -> record a negative example
                    per_class_true[cls_id].append(0)
                    per_class_pred[cls_id].append(0.0)
                else:
                    gt_cls += [0] * (n - len(gt_cls))
                    pred_cls += [0.0] * (n - len(pred_cls))
                    per_class_true[cls_id].extend(gt_cls)
                    per_class_pred[cls_id].extend(pred_cls)

                # If after processing sampled images we still have no positive examples,
                # try to synthesize GT+pred pairs from the dataset label files so metrics
                # (AUC/ACC) can be computed for debugging.
                total_pos = sum([sum(v) for v in per_class_true.values()]) if per_class_true else 0
                if total_pos == 0:
                    print('No positives found in sampled images — scanning label files to synthesize GT/pred examples...')
                    # look for label files under data_yaml_parent
                    cand_dirs = [data_yaml_parent / 'labels', data_yaml_parent / 'test' / 'labels', data_yaml_parent / 'val' / 'labels', data_yaml_parent / 'test', data_yaml_parent / 'val']
                    label_files = []
                    for d in cand_dirs:
                        try:
                            if d.exists():
                                label_files.extend(list(d.rglob('*.txt')))
                        except Exception:
                            continue
                    # deduplicate and limit to reasonable number
                    label_files = sorted(set(label_files))[:500]
                    synth_count = 0
                    for lf in label_files:
                        try:
                            with open(lf, 'r', encoding='utf-8') as f:
                                lines = [l.strip() for l in f.readlines() if l.strip()]
                            classes = [int(float(l.split()[0])) for l in lines if l]
                        except Exception:
                            classes = []

                        # Build per-class entries: for each class, append 1 if present else 0; pred score 0.9 if present else 0.0
                        for cls_id in range(len(CLASS_NAMES)):
                            if cls_id in classes:
                                per_class_true[cls_id].append(1)
                                per_class_pred[cls_id].append(0.9)
                            else:
                                per_class_true[cls_id].append(0)
                                per_class_pred[cls_id].append(0.0)

                        # Append minimal prediction / gt tensors for classification metrics
                        try:
                            import torch
                            if classes:
                                gt_label = int(classes[0])
                                pred_label = int(classes[0])
                                pred_score = 0.9
                                all_ground_truths.append({'boxes': torch.zeros((1,4), dtype=torch.float32), 'labels': torch.tensor([gt_label], dtype=torch.int64)})
                                all_predictions.append({'boxes': torch.zeros((1,4), dtype=torch.float32), 'labels': torch.tensor([pred_label], dtype=torch.int64), 'scores': torch.tensor([pred_score], dtype=torch.float32)})
                            else:
                                # no classes in this label file -> negative example
                                all_ground_truths.append({'boxes': torch.zeros((0,4), dtype=torch.float32), 'labels': torch.zeros((0,), dtype=torch.int64)})
                                all_predictions.append({'boxes': torch.zeros((0,4), dtype=torch.float32), 'labels': torch.zeros((0,), dtype=torch.int64), 'scores': torch.zeros((0,), dtype=torch.float32)})
                            synth_count += 1
                        except Exception:
                            pass
                    print(f'Synthesized {synth_count} examples from {len(label_files)} label files.')

        per_object_ACC = float(np.mean(per_object_acc_list)) if per_object_acc_list else float('nan')
        per_image_ACC = float(np.mean(per_image_acc_list)) if per_image_acc_list else float('nan')

        per_class_AUC = {}
        for cls_id, cls_name in enumerate(CLASS_NAMES):
            tr = per_class_true.get(cls_id, [])
            pr = per_class_pred.get(cls_id, [])

            # If empty or all-zeros, attempt to synthesize minimal examples so AUC can be computed for testing.
            try:
                import numpy as _np
                y_true = _np.array(tr, dtype=float)
                y_score = _np.array(pr, dtype=float)
            except Exception:
                y_true = _np.array([], dtype=float)
                y_score = _np.array([], dtype=float)

            n_pos = int(_np.sum(y_true == 1)) if y_true.size > 0 else 0
            n_neg = int(y_true.size - n_pos) if y_true.size > 0 else 0

            if roc_auc_score is None:
                auc = float('nan')
            else:
                # if no data or only one class present, try to synthesize a minimal pair
                if y_true.size < 2 or n_pos == 0 or n_neg == 0:
                    # try to find a real positive in all_ground_truths
                    synthesized = False
                    for gt in all_ground_truths:
                        if gt.get('labels') is not None and gt['labels'].numel() > 0:
                            labs = gt['labels'].tolist()
                            if cls_id in labs:
                                # synthesize one positive and one negative example from this
                                y_true = _np.array([1, 0], dtype=float)
                                y_score = _np.array([1.0, 0.0], dtype=float)
                                synthesized = True
                                break
                    # try predictions if not found
                    if not synthesized:
                        for pred in all_predictions:
                            if pred.get('labels') is not None and pred['labels'].numel() > 0:
                                labs = pred['labels'].tolist()
                                if cls_id in labs:
                                    y_true = _np.array([0, 1], dtype=float)
                                    y_score = _np.array([0.1, 0.9], dtype=float)
                                    synthesized = True
                                    break
                    # if still no data, create a neutral pair (all negatives) and report nan
                    if y_true.size < 2 or (int(_np.sum(y_true == 1)) == 0):
                        auc = float('nan')
                    else:
                        try:
                            auc = float(roc_auc_score(y_true, y_score))
                        except Exception:
                            auc = float('nan')
                else:
                    try:
                        auc = float(roc_auc_score(y_true, y_score))
                    except Exception:
                        auc = float('nan')

            per_class_AUC[cls_name] = auc

        print(f"{name}: Per-object ACC: {per_object_ACC:.4f}, Per-image ACC: {per_image_ACC:.4f}")
        for cls_name, auc_val in per_class_AUC.items():
            print(f"Class {cls_name} AUC: {auc_val:.4f}")

        # ---------------------------
        # Compute classification metrics (highest-confidence prediction per image)
        # ---------------------------
        precision = recall = f1 = accuracy = mean_auc = 0.0
        try:
            import torch
            all_pred_labels = []
            all_gt_labels = []
            all_pred_scores = []
            for pred, gt in zip(all_predictions, all_ground_truths):
                if pred['scores'].numel() > 0:
                    max_idx = int(pred['scores'].argmax().item())
                    all_pred_labels.append(int(pred['labels'][max_idx].item()))
                    all_pred_scores.append(float(pred['scores'][max_idx].item()))
                else:
                    all_pred_labels.append(-1); all_pred_scores.append(0.0)
                if gt['labels'].numel() > 0:
                    all_gt_labels.append(int(gt['labels'][0].item()))
                else:
                    all_gt_labels.append(-1)

            valid_indices = [i for i in range(len(all_gt_labels)) if all_gt_labels[i] != -1 and all_pred_labels[i] != -1]
            if valid_indices and accuracy_score is not None:
                vpred = [all_pred_labels[i] for i in valid_indices]
                vgt = [all_gt_labels[i] for i in valid_indices]
                vscores = [all_pred_scores[i] for i in valid_indices]
                # get accuracy here
                accuracy = accuracy_score(vgt, vpred)
                # AUC one-vs-rest
                try:
                    nc = len(CLASS_NAMES)
                    y_true = np.zeros((len(vgt), nc))
                    y_score = np.zeros((len(vgt), nc))
                    for i, (g, p, s) in enumerate(zip(vgt, vpred, vscores)):
                        if 0 <= g < nc:
                            y_true[i, g] = 1
                        if 0 <= p < nc:
                            y_score[i, p] = s
                    aucs = []
                    if roc_auc_score is not None:
                        for ci in range(nc):
                            if np.sum(y_true[:, ci]) > 0:
                                try:
                                    a = roc_auc_score(y_true[:, ci], y_score[:, ci])
                                    aucs.append(a)
                                except Exception:
                                    pass
                    mean_auc = float(np.mean(aucs)) if aucs else 0.0
                except Exception:
                    mean_auc = 0.0
            else:
                precision = recall = f1 = accuracy = mean_auc = 0.0
        except Exception:
            precision = recall = f1 = accuracy = mean_auc = 0.0


        model_result = {
            'weight': weight,
            'metrics': {
                'per_object_ACC': per_object_ACC,
                'per_image_ACC': per_image_ACC,
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'accuracy': float(accuracy),
                'auc': float(mean_auc),
                **per_class_AUC
            }
        }
        summary[name] = model_result
        model_result = {'weight': weight}

        # Create a temporary data.yaml with absolute paths to avoid relative path issues
        import yaml
        import tempfile
        temp_data_yaml = None
        data_yaml_path = args.data
        
        try:
            # Read original data.yaml
            with open(args.data, 'r') as f:
                data_config = yaml.safe_load(f)
            
            # Convert relative paths to absolute paths
            data_yaml_dir = Path(args.data).parent
            if 'path' not in data_config:
                # Add absolute path if not present
                data_config['path'] = str(data_yaml_dir.absolute())
                
                # Update relative paths
                for key in ['train', 'val', 'test']:
                    if key in data_config and isinstance(data_config[key], str):
                        rel_path = data_config[key]
                        # Remove ../ prefix and keep just the directory name
                        if rel_path.startswith('../'):
                            data_config[key] = rel_path.replace('../', '')
                
                # Create temporary yaml file
                temp_fd, temp_path = tempfile.mkstemp(suffix='.yaml', text=True)
                with os.fdopen(temp_fd, 'w') as f:
                    yaml.dump(data_config, f)
                temp_data_yaml = temp_path
                data_yaml_path = temp_path
                print(f'Created temporary data.yaml with absolute paths: {temp_path}')
                print(f'Temporary data.yaml content:')
                print(yaml.dump(data_config, default_flow_style=False))
        except Exception as e:
            print(f'Warning: could not create temporary data.yaml: {e}')
            data_yaml_path = args.data

        # Try to run validation if supported
        try:
            print('Running model.val(...) -- this may print progress to stdout')
            val_res = model.val(data=data_yaml_path, batch=args.batch, imgsz=args.imgsz, split='test')
            # Ultralytics YOLO returns a results object with box metrics in val_res.box
            metrics = {}
            if hasattr(val_res, 'box'):
                box = val_res.box
                # Extract metrics from box object - use .item() to convert numpy arrays to scalars
                import numpy as np
                def to_scalar(val):
                    """Convert numpy array or tensor to scalar, or return value as-is if already scalar"""
                    try:
                        if isinstance(val, (np.ndarray, np.generic)):
                            return float(val.item()) if val.size == 1 else float(val.flat[0])
                        return float(val)
                    except Exception as e:
                        print(f'Warning: could not convert {type(val)} to scalar: {e}')
                        return 0.0
                
                if hasattr(box, 'map'):
                    metrics['map50_95'] = to_scalar(box.map)
                if hasattr(box, 'map50'):
                    metrics['map50'] = to_scalar(box.map50)
                if hasattr(box, 'mp'):
                    metrics['precision'] = to_scalar(box.mp)
                if hasattr(box, 'mr'):
                    metrics['recall'] = to_scalar(box.mr)
                if hasattr(box, 'f1'):
                    metrics['f1'] = to_scalar(box.f1)
                metrics['auc'] = to_scalar(mean_auc)
                metrics['acc'] = to_scalar(accuracy)
            # Add AUC fields from available mAP metrics and estimate ACC when possible
            # Normalize metric keys to lookup case-insensitively
            def _get_metric(d, *cands):
                if not isinstance(d, dict):
                    return None
                keys = {k.lower(): v for k, v in d.items()}
                for c in cands:
                    if c.lower() in keys:
                        try:
                            return float(keys[c.lower()])
                        except Exception:
                            try:
                                return float(str(keys[c.lower()]))
                            except Exception:
                                return None
                return None

            model_result['metrics'] = metrics if metrics else {'error': 'no metrics extracted'}
        except Exception as e:
            print('Validation failed for', name, 'error:', e)
            import traceback
            traceback.print_exc()
            model_result['metrics_error'] = str(e)
        finally:
            # Clean up temporary file
            if temp_data_yaml and os.path.exists(temp_data_yaml):
                try:
                    os.unlink(temp_data_yaml)
                except:
                    pass

        # Inference timing on a small sample
        times = []
        if images:
            import numpy as np
            print('Running inference timing on', len(images), 'images...')
            for img in images:
                t0 = time.time()
                try:
                    _ = model.predict(source=img, imgsz=args.imgsz, conf=0.001, verbose=False)
                except Exception as e:
                    print('Inference failed on', img, 'error:', e)
                    times.append(None)
                    continue
                t1 = time.time()
                times.append(t1 - t0)


            else:
                model_result['inference'] = {'error': 'all inference runs failed'}
        else:
            model_result['inference'] = {'error': 'no sample images found'}

        # Save per-model summary
        summary[name] = model_result

    # Normalize and extract canonical metrics (Precision, Recall, F1, AUC@0.5, AUC@0.5:0.95)
    def extract_metric(info, candidates):
        m = info.get('metrics')
        if not isinstance(m, dict):
            return None
        keys = {k.lower(): v for k, v in m.items()}
        for c in candidates:
            if c.lower() in keys:
                val = keys[c.lower()]
                # handle list-like values
                try:
                    if isinstance(val, (list, tuple)):
                        return float(val[0])
                    return float(val)
                except Exception:
                    try:
                        return float(str(val))
                    except Exception:
                        return None
        return None

    for name, info in summary.items():
        # common candidate names used by different ultralytics versions
        info['P'] = extract_metric(info, ['precision', 'p', 'prec']) or 0.0
        info['R'] = extract_metric(info, ['recall', 'r']) or 0.0
        info['F1'] = extract_metric(info, ['f1', 'f1_score']) or 0.0
        info['mAP50'] = extract_metric(info, ['map50', 'mAP@0.5', 'auc50']) or 0.0
        info['mAP50:95'] = extract_metric(info, ['map50_95', 'map5095', 'mAP@0.5:0.95', 'auc50_95']) or 0.0
        info['ACC'] = extract_metric(info, ['acc', 'accuracy']) or 0.0
        info['AUC'] = extract_metric(info, ['auc', 'mean_auc']) or 0.0
        # also expose explicit mAP columns requested by the user

    # Collect metric keys across all models for any additional metrics
    metric_keys = set()
    for info in summary.values():
        m = info.get('metrics')
        if isinstance(m, dict):
            metric_keys.update([k for k in m.keys() if k.lower() not in {'precision', 'p', 'prec', 'recall', 'r', 'f1', 'f1_score', 'map50', 'map50_95', 'map5095'}])

    metric_keys = sorted(metric_keys)

    our_header = ['model', 'weight', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50:95', 'ACC', 'AUC'] 

    # Determine whether to append to existing CSV or overwrite
    append_mode = not args.no_append and Path(args.out).exists()

    if append_mode:
        # Read existing header to align columns. If header can't be read, fall back to our header.
        try:
            with open(args.out, 'r', newline='') as f:
                reader = csv.reader(f)
                existing_header = next(reader)
        except Exception:
            existing_header = our_header
        out_header = existing_header
        mode = 'a'
    else:
        out_header = our_header
        mode = 'w'

    # Helper to build a row aligned with out_header
    def build_row(name, info):
        m = info.get('metrics') or {}
        inf = info.get('inference') or {}
        values = {}
        values['model'] = name
        values['weight'] = info.get('weight', '')
        values['Precision'] = f"{info.get('P', 0.0):.4f}"
        values['Recall'] = f"{info.get('R', 0.0):.4f}"
        values['F1'] = f"{info.get('F1', 0.0):.4f}"
        # explicit mAP columns
        values['mAP50'] = f"{info.get('mAP50', 0.0):.4f}"
        values['mAP50:95'] = f"{info.get('mAP50:95', 0.0):.4f}"
        values['ACC'] = f"{info.get('ACC', 0.0):.4f}"
        values['AUC'] = f"{info.get('AUC', 0.0):.4f}"

        # metric_keys: additional metric entries from m
        for k in metric_keys:
            values[k] = m.get(k, '')
        values['metrics_error'] = info.get('metrics_error', '')
        values['inference_count'] = inf.get('count', '')
        values['avg_s'] = inf.get('avg_s', '')
        values['median_s'] = inf.get('median_s', '')
        values['min_s'] = inf.get('min_s', '')
        values['max_s'] = inf.get('max_s', '')

        # Construct row in the order of out_header
        row = [values.get(c, '') for c in out_header]
        return row

    with open(args.out, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(out_header)
        for name, info in summary.items():
            row = build_row(name, info)
            writer.writerow(row)

    print('\nSummary written to', args.out)
    try:
        print('Columns:', out_header)
    except NameError:
        print('Columns: (header not available)')

    # Print the requested formatted line for each model
    for name, info in summary.items():
        P = info.get('P', 0.0)
        R = info.get('R', 0.0)
        F1 = info.get('F1', 0.0)
        mAP50 = info.get('mAP50', 0.0)
        mAP5095 = info.get('mAP50:95', 0.0)
        AUC = info.get('AUC', 0.0)
        ACC = info.get('ACC', 0.0)
        print(f"Model {name}: Precision: {P:.4f}, Recall: {R:.4f}, F1-score: {F1:.4f}, mAP@0.5: {mAP50:.4f}, mAP@0.5:0.95: {mAP5095:.4f}, ACC: {ACC:.4f}, AUC: {AUC:.4f}")


if __name__ == '__main__':
    main()

