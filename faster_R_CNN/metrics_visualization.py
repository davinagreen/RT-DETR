from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = [
    'ants', 'bees', 'beetles', 'caterpillar', 'earthworms',
    'earwigs', 'grasshoppers', 'moths', 'slugs', 'snails',
    'wasps', 'weevils'
]


def load_results(json_path: str = "evaluation_results.json"):
    if not Path(json_path).exists():
        raise FileNotFoundError(f"The result file was not found: {json_path}, please run evaluate_faster_rcnn.py first")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def plot_ap_per_class(aps: list[float], split: str, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    # Some exports may contain "background class" AP, the length will be one more than the class name; here is compatible
    if len(aps) > len(CLASS_NAMES):
        aps_to_plot = aps[:len(CLASS_NAMES)]
        names = CLASS_NAMES
    elif len(aps) < len(CLASS_NAMES):
        # If there are fewer, use generic names to fill in, to avoid scale mismatch
        aps_to_plot = aps + [0.0] * (len(CLASS_NAMES) - len(aps))
        names = CLASS_NAMES
    else:
        aps_to_plot = aps
        names = CLASS_NAMES

    x = np.arange(len(aps_to_plot))
    plt.figure(figsize=(12, 4))
    plt.bar(x, aps_to_plot, color="#4e79a7")
    plt.xticks(x, names, rotation=35, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("AP")
    plt.title(f"AP per Class - {split}")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    out_path = save_dir / f"ap_per_class_{split}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def plot_summary_compare(valid: dict, test: dict, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    # Update the metrics list, containing two mAP values
    metrics = ["mAP@0.5", "mAP@0.5:0.95", "precision", "recall", "f1_score", "accuracy", "auc"]
    v_vals = [valid[m] for m in metrics]
    t_vals = [test[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.38
    plt.figure(figsize=(10, 4))
    plt.bar(x - width / 2, v_vals, width, label="valid", color="#59a14f")
    plt.bar(x + width / 2, t_vals, width, label="test", color="#e15759")
    plt.xticks(x, metrics, rotation=15, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Metrics Comparison (Valid vs Test)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    out_path = save_dir / "metrics_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    results = load_results()
    valid = results["validation"]
    test = results["test"]

    out_dir = Path("metrics_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Each class AP histogram - support new key names
    # Generate both mAP@0.5 and mAP@0.5:0.95 if available
    ap_key_50_95 = "AP_per_class@0.5:0.95"
    ap_key_50 = "AP_per_class@0.5"
    ap_key_old = "AP_per_class"  # Compatible with old versions
    
    # Generate validation set AP charts
    if ap_key_50_95 in valid:
        plot_ap_per_class(valid[ap_key_50_95], "valid@0.5:0.95", out_dir)
    if ap_key_50 in valid:
        plot_ap_per_class(valid[ap_key_50], "valid@0.5", out_dir)
    elif ap_key_old in valid and ap_key_50_95 not in valid:
        # Only use old key if new keys don't exist
        plot_ap_per_class(valid[ap_key_old], "valid", out_dir)
    
    # Generate test set AP charts
    if ap_key_50_95 in test:
        plot_ap_per_class(test[ap_key_50_95], "test@0.5:0.95", out_dir)
    if ap_key_50 in test:
        plot_ap_per_class(test[ap_key_50], "test@0.5", out_dir)
    elif ap_key_old in test and ap_key_50_95 not in test:
        # Only use old key if new keys don't exist
        plot_ap_per_class(test[ap_key_old], "test", out_dir)

    # Overview metrics comparison
    plot_summary_compare(valid, test, out_dir)

    print(f"Visualization completed, file output directory: {out_dir.resolve()}")


if __name__ == "__main__":
    main()


