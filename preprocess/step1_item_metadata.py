"""
Step 1: Item metadata processing.

Input:
  meta_{dataset}.json.gz  (under --original-data directory)

Output:
  dict/{dataset}/item_final.csv
  dict/{dataset}/id2text.npy
  dict/{dataset}/id2imageURL.npy
"""
import argparse
import time
from pathlib import Path

import numpy as np

from config import (
    DATASETS,
    DEFAULT_ORIGINAL_DATA,
    DICT_DIR,
    ITEM_BLACKLIST,
)
from utils import build_item_metadata, ensure_dir, load_json_gz_df


def run(dataset: str, original_data_dir: Path):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    meta_path = original_data_dir / f"meta_{dataset}.json.gz"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata file: {meta_path}\n"
            "Download Amazon metadata and pass --original-data /path/to/json.gz/dir"
        )

    print(f"[Step 1] Processing item metadata for {dataset}")
    meta_df = load_json_gz_df(meta_path)
    item_final = build_item_metadata(meta_df, blacklist=ITEM_BLACKLIST.get(dataset, []))

    dict_dir = ensure_dir(DICT_DIR / dataset)
    item_final.to_csv(dict_dir / "item_final.csv", index=False)

    id2image = {row["asin"]: row["image"] for _, row in item_final.iterrows()}
    id2text = {row["asin"]: row["text"] for _, row in item_final.iterrows()}
    np.save(dict_dir / "id2imageURL.npy", id2image)
    np.save(dict_dir / "id2text.npy", id2text)

    print(f"  items kept: {len(item_final)}")
    print(f"  saved to: {dict_dir}")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("done")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 1: item metadata")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASETS.keys()),
        help="Dataset name",
    )
    parser.add_argument(
        "--original-data",
        type=Path,
        default=DEFAULT_ORIGINAL_DATA,
        help="Directory containing Amazon .json.gz files",
    )
    args = parser.parse_args()
    run(args.dataset, args.original_data)


if __name__ == "__main__":
    main()
