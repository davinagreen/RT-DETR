#!/usr/bin/env python3
"""
Batch runner helper for compare_models.py

This script collects weight files under requested directories and invokes
compare_models.py with a comma-separated --weights argument.

Usage (PowerShell):
    cd C:/Users/Joy/Desktop/COMP9517/COMP9517_project/yolo
    python ./run_batch_compare.py --roots "yolo8/10epoch,yolo8/50epoch,yolo11/10epoch,yolo11/50epoch" --samples 50 --out compare_results.csv

The script runs compare_models.py located in the same folder.
"""

from pathlib import Path
import argparse
import subprocess
import sys
import shlex

# Default roots updated to the actual run subfolders in this repository
DEFAULT_ROOTS = [
    'yolo8/10epoch/yolo8m-10epoch',
    'yolo8/10epoch/yolo8n-10epoch',
    'yolo8/10epoch/yolo8s-10epoch',
    'yolo8/50epoch/yolo8m-50epoch',
    'yolo8/50epoch/yolo8n-50epoch',
    'yolo8/50epoch/yolo8n-without-datapreproc',
    'yolo8/50epoch/yolo8s-50epoch',
    'yolo11/10epoch/yolo11m-10epoch',
    'yolo11/10epoch/yolo11n-10epoch',
    'yolo11/10epoch/yolo11s-10epoch',
    'yolo11/50epoch/yolo11m-50epoch',
    'yolo11/50epoch/yolo11n-50epoch',
    'yolo11/50epoch/yolo11s-50epoch',
]


def find_weights_under(root: Path):
    """Return list of weight files (absolute str) under root matching weights/best.pt or any .pt inside weights."""
    out = []
    if not root.exists():
        return out
    # Search for common patterns
    for p in sorted(root.rglob('weights/best.pt')):
        out.append(str(p.resolve()))
    # fallback: any .pt under a weights/ folder
    for p in sorted(root.rglob('weights/*.pt')):
        if str(p.resolve()) not in out:
            out.append(str(p.resolve()))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', default=','.join(DEFAULT_ROOTS), help='comma-separated paths (relative to this script) to search for weights')
    parser.add_argument('--samples', type=int, default=2000, help='samples passed to compare_models.py')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--out', default='compare_results.csv')
    parser.add_argument('--no-append', action='store_true', help='pass through to compare_models.py')
    parser.add_argument('--dry-run', action='store_true', help='print command but do not run')
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    # parse roots relative to script_dir
    roots = [r.strip() for r in args.roots.split(',') if r.strip()]
    weight_paths = []
    for r in roots:
        root_path = (script_dir / r).resolve()
        found = find_weights_under(root_path)
        if not found:
            print(f'Warning: no weights found under {root_path}')
        else:
            print(f'Found {len(found)} weights under {root_path}')
            weight_paths.extend(found)

    if not weight_paths:
        print('No weight files discovered. Exiting.')
        sys.exit(1)

    # de-duplicate while preserving order
    seen = set()
    weights_unique = []
    for p in weight_paths:
        if p not in seen:
            seen.add(p)
            weights_unique.append(p)

    weights_arg = ','.join(weights_unique)

    cmp_script = script_dir / 'compare_models.py'
    if not cmp_script.exists():
        print(f'Error: compare_models.py not found at {cmp_script}. Run this script from the yolo/ directory.')
        sys.exit(2)

    cmd = [sys.executable, str(cmp_script), '--weights', weights_arg, '--samples', str(args.samples), '--imgsz', str(args.imgsz), '--batch', str(args.batch), '--out', args.out]
    if args.no_append:
        cmd.append('--no-append')

    # Pretty print
    cmd_str = ' '.join(shlex.quote(c) for c in cmd)
    print('Running command:')
    print(cmd_str)

    if args.dry_run:
        print('\nDry-run mode, not executing')
        return

    try:
        subprocess.run(cmd, check=True, cwd=str(script_dir))
    except subprocess.CalledProcessError as e:
        print('compare_models.py exited with non-zero status:', e.returncode)
        sys.exit(e.returncode)


if __name__ == '__main__':
    main()
