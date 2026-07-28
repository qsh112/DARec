import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR, DICT_DIR
from utils import ensure_dir


def download_images(dataset: str, timeout: int = 20, skip_existing: bool = True):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    data_dir = DATASETS_DIR / dataset
    dict_dir = DICT_DIR / dataset
    asin_path = data_dir / "asinlist.npy"
    url_path = dict_dir / "id2imageURL.npy"
    if not asin_path.exists():
        raise FileNotFoundError(f"Missing {asin_path}. Run step3_split_dataset.py first.")
    if not url_path.exists():
        raise FileNotFoundError(f"Missing {url_path}. Run step1_item_metadata.py first.")

    asin_list = np.load(asin_path, allow_pickle=True)
    id2url = np.load(url_path, allow_pickle=True).item()
    img_dir = ensure_dir(data_dir / "img")

    ok, skip, fail = 0, 0, 0
    print(f"[Step 4-0] Downloading images for {dataset} -> {img_dir}")
    for asin in tqdm(asin_list, desc="download"):
        out_path = img_dir / f"{asin}.jpg"
        if skip_existing and out_path.exists():
            skip += 1
            continue
        url = id2url.get(asin)
        if not url:
            fail += 1
            continue
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "MMID-preprocess/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out_path.write_bytes(resp.read())
            ok += 1
        except (urllib.error.URLError, TimeoutError, OSError):
            fail += 1

    print(f"  downloaded: {ok}, skipped: {skip}, failed: {fail}")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 4-0: download images")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--redownload", action="store_true")
    args = parser.parse_args()
    download_images(args.dataset, timeout=args.timeout, skip_existing=not args.redownload)


if __name__ == "__main__":
    main()
