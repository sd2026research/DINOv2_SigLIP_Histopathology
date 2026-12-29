import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import verify_dataset_split

def main():
    parser = argparse.ArgumentParser(description="Verify WSI-level (70/15/15) and 18,000-patch dataset distribution")
    parser.add_argument("--data_dir", required=True, help="Root dataset folder containing train/val/test")
    parser.add_argument("--strict", action="store_true", help="Exit with error if counts do not match expected dataset split")
    args = parser.parse_args()
    verify_dataset_split(args.data_dir, strict=args.strict)

if __name__ == "__main__":
    main()
