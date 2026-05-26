import os
import time
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

# =========================
# 基本设置
# =========================

N_CLASSES = 12               # 昆虫类别 0–11
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)

DATA_ROOT = Path("archive")                  # 原始 YOLO 标签
IMG_ROOT = Path("archive_preprocessed")      # 预处理后的图片
OUT_ROOT = Path("traditional_all_results")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# =========================
# 工具函数：YOLO 读框、坐标、IoU
# =========================

def read_yolo_labels(label_path):
    """返回 [(cls, x_c, y_c, w, h), ...] 归一化坐标"""
    if not label_path.exists():
        return []
    out = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:])
            out.append((cls_id, x_c, y_c, w, h))
    return out


def xywh_rel_to_xyxy_abs(x_c, y_c, w, h, img_w, img_h):
    """YOLO 归一化坐标 -> 绝对像素 (x1, y1, x2, y2)"""
    cx = x_c * img_w
    cy = y_c * img_h
    bw = w * img_w
    bh = h * img_h
    x1 = max(0, int(round(cx - bw / 2)))
    y1 = max(0, int(round(cy - bh / 2)))
    x2 = min(img_w - 1, int(round(cx + bw / 2)))
    y2 = min(img_h - 1, int(round(cy + bh / 2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def iou_xyxy(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (a1 + a2 - inter + 1e-8)


# =========================
# 1. 训练 / 测试 patch 元数据：GT + 抖动
# =========================

def build_metadata_crops(split, jitter=False,
                         n_jitter_per_gt=5,
                         jitter_pos_frac=0.2,
                         jitter_scale_frac=0.2):
    """
    返回列表：
    [{
        "img_path": str,
        "bbox": [x1,y1,x2,y2],
        "cls": int
    }, ...]
    对 train 使用 jitter=True；对 valid/test 用 jitter=False（只用干净 GT）
    """
    img_dir = IMG_ROOT / split / "images"
    lbl_dir = DATA_ROOT / split / "labels"

    image_paths = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ])

    metadata = []
    for img_path in tqdm(image_paths, desc=f"metadata-{split}"):
        label_path = lbl_dir / (img_path.stem + ".txt")
        labels = read_yolo_labels(label_path)
        if not labels:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        for cls_id, x_c, y_c, bw, bh in labels:
            base_box = xywh_rel_to_xyxy_abs(x_c, y_c, bw, bh, w, h)
            if base_box is None:
                continue

            # 干净 GT 一定加入
            metadata.append({
                "img_path": str(img_path),
                "bbox": list(base_box),
                "cls": cls_id,
            })

            if not jitter:
                continue

            # 抖动产生更多训练样本
            bx1, by1, bx2, by2 = base_box
            bw_px = bx2 - bx1
            bh_px = by2 - by1
            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0

            for _ in range(n_jitter_per_gt):
                # 位置偏移
                dx = (random.uniform(-jitter_pos_frac, jitter_pos_frac)
                      * bw_px)
                dy = (random.uniform(-jitter_pos_frac, jitter_pos_frac)
                      * bh_px)
                # 尺寸缩放
                scale_w = 1.0 + random.uniform(-jitter_scale_frac,
                                               jitter_scale_frac)
                scale_h = 1.0 + random.uniform(-jitter_scale_frac,
                                               jitter_scale_frac)

                new_bw = max(4.0, bw_px * scale_w)
                new_bh = max(4.0, bh_px * scale_h)
                ncx = cx + dx
                ncy = cy + dy

                x1 = int(round(ncx - new_bw / 2))
                y1 = int(round(ncy - new_bh / 2))
                x2 = int(round(ncx + new_bw / 2))
                y2 = int(round(ncy + new_bh / 2))

                x1 = max(0, min(x1, w - 2))
                y1 = max(0, min(y1, h - 2))
                x2 = max(x1 + 1, min(x2, w - 1))
                y2 = max(y1 + 1, min(y2, h - 1))
                jitter_box = (x1, y1, x2, y2)

                if iou_xyxy(jitter_box, base_box) < 0.5:
                    continue

                metadata.append({
                    "img_path": str(img_path),
                    "bbox": [x1, y1, x2, y2],
                    "cls": cls_id,
                })

    return metadata


# =========================
# 2. 特征提取
# =========================

def crop_patch(img, bbox, out_size=None):
    x1, y1, x2, y2 = bbox
    patch = img[y1:y2, x1:x2]
    if out_size is not None:
        patch = cv2.resize(patch, out_size, interpolation=cv2.INTER_AREA)
    return patch


def extract_hog(patch, use_skimage=False):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    win_size = (128, 128)
    gray = cv2.resize(gray, win_size, interpolation=cv2.INTER_AREA)

    hog = cv2.HOGDescriptor(
        _winSize=win_size,
        _blockSize=(32, 32),
        _blockStride=(16, 16),
        _cellSize=(16, 16),
        _nbins=9,
    )
    feat = hog.compute(gray).reshape(-1).astype(np.float32)
    return feat


def extract_color_hist(patch, bins=32):
    chans = cv2.split(patch)
    hists = []
    for c in chans:
        hist = cv2.calcHist([c], [0], None, [bins], [0, 256]).flatten()
        hists.append(hist)
    v = np.concatenate(hists, axis=0).astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-8)
    return v


def orb_descriptors(patch, orb):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    kp, des = orb.detectAndCompute(gray, None)
    if des is None:
        return None
    return des.astype(np.float32)


def build_orb_vocab(patches_meta, max_desc=200000, vocab_size=256, seed=42):
    orb = cv2.ORB_create(nfeatures=800)
    kmeans = MiniBatchKMeans(
        n_clusters=vocab_size,
        batch_size=10000,
        random_state=seed,
        n_init=3,
        max_iter=100,
    )

    collected = 0
    img_cache = {}
    for meta in tqdm(patches_meta, desc="ORB-BoW-vocab"):
        img_path = meta["img_path"]
        bbox = meta["bbox"]

        if img_path not in img_cache:
            img_cache[img_path] = cv2.imread(img_path)
        img = img_cache[img_path]
        if img is None:
            continue

        patch = crop_patch(img, bbox)
        des = orb_descriptors(patch, orb)
        if des is None or len(des) == 0:
            continue

        if collected >= max_desc:
            break

        chunk = des
        if collected + len(chunk) > max_desc:
            chunk = chunk[: max_desc - collected]
        kmeans.partial_fit(chunk)
        collected += len(chunk)

    return orb, kmeans


def orb_bow_hist(patch, orb, kmeans, vocab_size):
    des = orb_descriptors(patch, orb)
    if des is None or len(des) == 0:
        return np.zeros((vocab_size,), dtype=np.float32)
    preds = kmeans.predict(des)
    hist = np.bincount(preds, minlength=vocab_size).astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


# =========================
# 3. 分类训练 + 混淆矩阵
# =========================

def make_confusion_plot(y_true, y_pred, classes, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center", fontsize=6)
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fit_eval_classifier(name, feat_name,
                        Xtr, ytr, Xte, yte,
                        out_dir, classes,
                        need_scaler=True):
    """
    返回 (clf, scaler, metrics_dict)
    """
    if feat_name == "hog":
        clf = LinearSVC(max_iter=5000, random_state=RANDOM_SEED)
    elif feat_name == "colorhist":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
    elif feat_name == "orb-bow":
        clf = KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
        )
    else:
        raise ValueError("unknown feature")

    if need_scaler:
        scaler = StandardScaler(with_mean=False)
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
    else:
        scaler = None
        Xtr_s, Xte_s = Xtr, Xte

    t0 = time.time()
    clf.fit(Xtr_s, ytr)
    t1 = time.time()
    y_pred = clf.predict(Xte_s)
    t2 = time.time()

    acc = accuracy_score(yte, y_pred)
    p = precision_score(yte, y_pred, average="macro", zero_division=0)
    r = recall_score(yte, y_pred, average="macro", zero_division=0)
    f1 = f1_score(yte, y_pred, average="macro", zero_division=0)

    lb = LabelBinarizer()
    lb.fit(classes)
    y_true_bin = lb.transform(yte)
    y_pred_bin = lb.transform(y_pred)
    try:
        auc = roc_auc_score(
            y_true_bin,
            y_pred_bin,
            average="macro",
            multi_class="ovr",
        )
    except Exception:
        auc = float("nan")

    make_confusion_plot(
        yte,
        y_pred,
        classes,
        out_dir / f"{feat_name}___{name}_cm.png",
    )

    metrics = {
        "model": name,
        "feature": feat_name,
        "precision": p,
        "recall": r,
        "f1": f1,
        "accuracy": acc,
        "auc": auc,
        "train_time_s": t1 - t0,
        "test_time_s": t2 - t1,
    }
    return clf, scaler, metrics


# =========================
# 4. 滑动窗口检测 + mAP
# =========================

def sliding_windows(img_shape,
                    win_sizes=((64, 64), (96, 96)),
                    stride_frac=0.25):
    """
    生成所有滑动窗口 bbox (x1,y1,x2,y2)
    """
    h, w = img_shape[:2]
    windows = []
    for (ww, hh) in win_sizes:
        stride_x = max(4, int(ww * stride_frac))
        stride_y = max(4, int(hh * stride_frac))
        for y in range(0, h - hh + 1, stride_y):
            for x in range(0, w - ww + 1, stride_x):
                x1 = x
                y1 = y
                x2 = x + ww
                y2 = y + hh
                windows.append((x1, y1, x2, y2))
    return windows


def collect_detections_on_split(
    split,
    feat_name,
    clf,
    scaler,
    orb=None,
    kmeans=None,
    bow_vocab_size=256,
    score_thresh=0.1,
):
    """
    返回 detections, gts:
    detections: list of dict {
        "img_id": str,
        "cls": int,
        "score": float,
        "bbox": [x1,y1,x2,y2]
    }
    gts: dict[img_id] -> list[{"cls":int,"bbox":[x1,y1,x2,y2]}]
    """
    img_dir = IMG_ROOT / split / "images"
    lbl_dir = DATA_ROOT / split / "labels"

    image_paths = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ])

    gts = {}
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = lbl_dir / (img_path.stem + ".txt")
        labels = read_yolo_labels(label_path)
        gt_list = []
        for cls_id, x_c, y_c, bw, bh in labels:
            box = xywh_rel_to_xyxy_abs(x_c, y_c, bw, bh, w, h)
            if box is None:
                continue
            gt_list.append({"cls": cls_id, "bbox": list(box)})
        gts[img_path.name] = gt_list

    detections = []

    for img_path in tqdm(image_paths, desc=f"detect-{feat_name}-{split}"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        win_boxes = sliding_windows(img.shape)
        feats = []
        boxes = []
        for box in win_boxes:
            patch = crop_patch(img, box)

            if feat_name == "hog":
                feat = extract_hog(patch)
            elif feat_name == "colorhist":
                feat = extract_color_hist(patch)
            elif feat_name == "orb-bow":
                feat = orb_bow_hist(patch, orb, kmeans, bow_vocab_size)
            else:
                continue

            feats.append(feat)
            boxes.append(box)

        if not feats:
            continue

        X = np.stack(feats, axis=0)
        if scaler is not None:
            Xs = scaler.transform(X)
        else:
            Xs = X

        # 这里简单用 decision_function / predict_proba 的 max 值当 score
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(Xs)
            scores = probs.max(axis=1)
            cls_ids = probs.argmax(axis=1)
        elif hasattr(clf, "decision_function"):
            dec = clf.decision_function(Xs)
            if dec.ndim == 1:
                scores = np.abs(dec)
                cls_ids = (dec > 0).astype(int)
            else:
                scores = dec.max(axis=1)
                cls_ids = dec.argmax(axis=1)
        else:
            preds = clf.predict(Xs)
            scores = np.ones(len(preds), dtype=np.float32) * 0.5
            cls_ids = preds

        for box, c, s in zip(boxes, cls_ids, scores):
            if s < score_thresh:
                continue
            det = {
                "img_id": img_path.name,
                "cls": int(c),
                "score": float(s),
                "bbox": list(box),
            }
            detections.append(det)

    return detections, gts


def voc_ap(rec, prec):
    """11-point AP"""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = prec[rec >= t].max() if np.any(rec >= t) else 0.0
        ap += p / 11.0
    return ap


def eval_map_for_class(detections, gts, cls_id, iou_thresh):
    """
    单一类别、单一 IoU 阈值
    detections: list of det dict (所有图片)
    gts: dict[img_id] -> list[{"cls","bbox"}]
    """
    # 取该类的 GT
    gt_boxes = {}
    npos = 0
    for img_id, objs in gts.items():
        boxes = [o["bbox"] for o in objs if o["cls"] == cls_id]
        gt_boxes[img_id] = {"boxes": boxes, "matched": [False] * len(boxes)}
        npos += len(boxes)

    # 取该类的检测
    dets = [d for d in detections if d["cls"] == cls_id]
    if not dets or npos == 0:
        return 0.0

    dets = sorted(dets, key=lambda x: -x["score"])
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))

    for i, d in enumerate(dets):
        img_id = d["img_id"]
        box = d["bbox"]
        if img_id not in gt_boxes:
            fp[i] = 1
            continue

        gtd = gt_boxes[img_id]
        gt_bboxes = gtd["boxes"]
        matched = gtd["matched"]

        ious = np.array([iou_xyxy(box, gt_box) for gt_box in gt_bboxes])
        if len(ious) == 0:
            fp[i] = 1
            continue

        j = np.argmax(ious)
        if ious[j] >= iou_thresh and not matched[j]:
            tp[i] = 1
            matched[j] = True
        else:
            fp[i] = 1

    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    rec = tp / float(npos + 1e-8)
    prec = tp / np.maximum(tp + fp, 1e-8)
    return voc_ap(rec, prec)


def compute_detection_metrics(detections, gts, classes, out_path_json):
    """
    返回:
    {
        "mAP50": float,
        "mAP50_95": float,
        "AP_per_class_iou_0_5": {...},
        "AP_per_class_mean_0_5_to_0_95": {...}
    }
    """
    iou_thresholds = np.arange(0.5, 1.0, 0.05)

    ap_50_per_class = {}
    ap_mean_per_class = {}

    for cls_id in classes:
        aps = []
        for iou_t in iou_thresholds:
            ap = eval_map_for_class(detections, gts, cls_id, iou_t)
            aps.append(ap)
            if abs(iou_t - 0.5) < 1e-6:
                ap_50_per_class[str(cls_id)] = ap
        ap_mean_per_class[str(cls_id)] = float(np.mean(aps))

    mAP50 = float(
        np.mean([ap_50_per_class[str(c)] for c in classes])
        if classes else 0.0
    )
    mAP50_95 = float(
        np.mean([ap_mean_per_class[str(c)] for c in classes])
        if classes else 0.0
    )

    metrics = {
        "mAP50": mAP50,
        "mAP50_95": mAP50_95,
        "AP_per_class_iou_0_5": ap_50_per_class,
        "AP_per_class_mean_0_5_to_0_95": ap_mean_per_class,
    }

    with open(out_path_json, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


# =========================
# 5. 主流程
# =========================

def main():
    # ---------- 1) metadata ----------
    train_meta = build_metadata_crops(
        "train",
        jitter=True,
        n_jitter_per_gt=5,
        jitter_pos_frac=0.2,
        jitter_scale_frac=0.2,
    )
    valid_meta = build_metadata_crops("valid", jitter=False)
    test_meta = build_metadata_crops("test", jitter=False)

    # 如果 valid 没有，就用 test 做分类评估
    eval_meta = valid_meta if len(valid_meta) > 0 else test_meta

    classes = list(range(N_CLASSES))

    # ---------- 2) 提取三种特征 ----------
    # 2.1 HOG
    def build_feats(meta_list, feat_type, orb=None, kmeans=None, vocab_size=256):
        img_cache = {}
        feats = []
        labels = []
        for m in tqdm(meta_list, desc=f"feats-{feat_type}"):
            img_path = m["img_path"]
            bbox = m["bbox"]
            cls_id = m["cls"]
            if img_path not in img_cache:
                img_cache[img_path] = cv2.imread(img_path)
            img = img_cache[img_path]
            if img is None:
                continue
            patch = crop_patch(img, bbox)
            if feat_type == "hog":
                f = extract_hog(patch)
            elif feat_type == "colorhist":
                f = extract_color_hist(patch)
            elif feat_type == "orb-bow":
                f = orb_bow_hist(patch, orb, kmeans, vocab_size)
            else:
                continue
            feats.append(f)
            labels.append(cls_id)
        X = np.stack(feats, axis=0)
        y = np.array(labels, dtype=np.int64)
        return X, y

    # ORB-BoW 词典基于 train_meta
    orb, bow_kmeans = build_orb_vocab(train_meta, max_desc=200000,
                                      vocab_size=256, seed=RANDOM_SEED)

    # HOG
    Xtr_hog, ytr = build_feats(train_meta, "hog")
    Xev_hog, yev = build_feats(eval_meta, "hog")

    # ColorHist
    Xtr_ch, _ = build_feats(train_meta, "colorhist")
    Xev_ch, _ = build_feats(eval_meta, "colorhist")

    # ORB-BoW
    Xtr_orb, _ = build_feats(train_meta, "orb-bow",
                             orb=orb, kmeans=bow_kmeans, vocab_size=256)
    Xev_orb, _ = build_feats(eval_meta, "orb-bow",
                             orb=orb, kmeans=bow_kmeans, vocab_size=256)

    # ---------- 3) 训练 + 分类评估 ----------
    results = []

    # HOG + Linear SVM
    hog_clf, hog_scaler, r_hog = fit_eval_classifier(
        "linear_svm",
        "hog",
        Xtr_hog,
        ytr,
        Xev_hog,
        yev,
        OUT_ROOT,
        classes,
        need_scaler=True,
    )
    results.append(r_hog)

    # ColorHist + RF
    ch_clf, ch_scaler, r_ch = fit_eval_classifier(
        "randomforest",
        "colorhist",
        Xtr_ch,
        ytr,
        Xev_ch,
        yev,
        OUT_ROOT,
        classes,
        need_scaler=False,
    )
    results.append(r_ch)

    # ORB-BoW + kNN
    orb_clf, orb_scaler, r_orb = fit_eval_classifier(
        "knn",
        "orb-bow",
        Xtr_orb,
        ytr,
        Xev_orb,
        yev,
        OUT_ROOT,
        classes,
        need_scaler=True,
    )
    results.append(r_orb)

    # 保存 CSV + summary
    import csv
    csv_path = OUT_ROOT / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    summary = {
        r["feature"] + "+" + r["model"]: {
            k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else r[k])
            for k in r if k not in ["feature", "model"]
        }
        for r in results
    }
    with open(OUT_ROOT / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---------- 4) 三个模型各自做检测 + mAP ----------
    # 只在 test split 上做
    # ColorHist + RF
    det_ch, gts = collect_detections_on_split(
        "test",
        "colorhist",
        ch_clf,
        ch_scaler,
    )
    compute_detection_metrics(
        det_ch,
        gts,
        classes,
        OUT_ROOT / "detection_colorhist_rf.json",
    )

    # HOG + Linear SVM
    det_hog, gts2 = collect_detections_on_split(
        "test",
        "hog",
        hog_clf,
        hog_scaler,
    )
    compute_detection_metrics(
        det_hog,
        gts2,
        classes,
        OUT_ROOT / "detection_hog_svm.json",
    )

    # ORB-BoW + kNN
    det_orb, gts3 = collect_detections_on_split(
        "test",
        "orb-bow",
        orb_clf,
        orb_scaler,
        orb=orb,
        kmeans=bow_kmeans,
        bow_vocab_size=256,
    )
    compute_detection_metrics(
        det_orb,
        gts3,
        classes,
        OUT_ROOT / "detection_orb_knn.json",
    )


if __name__ == "__main__":
    main()
