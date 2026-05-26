from pathlib import Path
import sys


project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

try:
	from data_preprocess.data_preprocess import batch_preprocess
except Exception:
	raise

# Paths are relative to the workspace root (two levels up from this file)
workspace_root = Path(__file__).resolve().parents[2]
raw_test = workspace_root / "raw_data" / "test" / "images"
pre_test = workspace_root / "preprocessed_data" / "test" / "images"
raw_valid = workspace_root / "raw_data" / "valid" / "images"
pre_valid = workspace_root / "preprocessed_data" / "valid" / "images"

for src, dst in ((raw_test, pre_test), (raw_valid, pre_valid)):
	if not src.exists():
		print(f"Warning: source path does not exist: {src}")
	dst.parent.mkdir(parents=True, exist_ok=True)
	print(f"Processing: {src} -> {dst}")
	batch_preprocess(str(src), str(dst))