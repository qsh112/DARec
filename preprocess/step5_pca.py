import argparse
import time

import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR, MATRIX_NAMES, PCA_DIM


def run(dataset: str, dim: int = PCA_DIM):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    data_dir = DATASETS_DIR / dataset
    print(f"[Step 5] PCA -> {dim} dimensions for {dataset}")
    start = time.time()

    for matrix_name in tqdm(MATRIX_NAMES, desc="PCA"):
        origin_path = data_dir / f"{matrix_name}.npy"
        if not origin_path.exists():
            raise FileNotFoundError(
                f"Missing {origin_path}. Complete Step 4 feature extraction first."
            )
        origin = np.load(origin_path)
        reduced = PCA(n_components=dim).fit_transform(origin)
        save_path = data_dir / f"{matrix_name}pca.npy"
        np.save(save_path, reduced)
        print(f"  {matrix_name}: {origin.shape} -> {reduced.shape}")

    print(f"done in {time.time() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 5: PCA")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--dim", type=int, default=PCA_DIM)
    args = parser.parse_args()
    run(args.dataset, args.dim)


if __name__ == "__main__":
    main()
