import argparse
import pickle
import shutil
import time
from pathlib import Path
from typing import Optional

from config import (
    COOCCUR_NUM_NEGATIVES,
    COOCCUR_RANDOM_SEED,
    COOCCUR_TOP_K,
    DATASETS,
    DATASETS_DIR,
)
from cooccurrence import build_cooccurrence_graph, build_frequency_data
from utils import ensure_dir


def _is_split_format(blob) -> bool:
    """Step 3 output: 6-element session pickle."""
    return isinstance(blob, (list, tuple)) and len(blob) == 6


def _is_mmid_format(blob) -> bool:
    """Final MMID training format: 3-element pickle."""
    return isinstance(blob, (list, tuple)) and len(blob) == 3


def run(
    dataset: str,
    source_data_dir: Optional[Path] = None,
    backup: bool = True,
    force: bool = False,
):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    n_node = DATASETS[dataset]["n_node"]
    out_dir = ensure_dir(DATASETS_DIR / dataset)

    if source_data_dir is not None:
        for name in ("train.txt", "test.txt"):
            src = source_data_dir / name
            if src.exists():
                shutil.copy2(src, out_dir / name)

    train_path = out_dir / "train.txt"
    test_path = out_dir / "test.txt"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train/test under {out_dir}. Run Step 3 first."
        )

    print(f"[Step 6] Building MMID dataset for {dataset}")
    split_train = pickle.load(open(train_path, "rb"))
    split_test = pickle.load(open(test_path, "rb"))

    if _is_mmid_format(split_train) and not force:
        raise ValueError(
            "train.txt is already in MMID format (3 elements). "
            "Restore Step 3 split files or pass --source-data-dir."
        )
    if not _is_split_format(split_train) or not _is_split_format(split_test):
        raise ValueError("Expected Step 3 split format (6 elements) in train/test.")

    train_sessions = split_train[0]
    train_labels = split_train[5]
    test_sessions = split_test[0]
    test_labels = split_test[5]

    if backup:
        for name, blob in (("train_split.txt", split_train), ("test_split.txt", split_test)):
            backup_path = out_dir / name
            if not backup_path.exists():
                with open(backup_path, "wb") as f:
                    pickle.dump(blob, f)
                print(f"  backup saved: {backup_path}")

    print(f"  train sessions: {len(train_sessions)}")
    print(f"  test sessions: {len(test_sessions)}")

    adjacency_data = build_cooccurrence_graph(train_sessions, n_node)
    pos_items, neg_items, weights = build_frequency_data(
        train_sessions,
        n_node,
        top_k=COOCCUR_TOP_K,
        num_negatives=COOCCUR_NUM_NEGATIVES,
        seed=COOCCUR_RANDOM_SEED,
    )

    mmid_train = [train_sessions, adjacency_data, train_labels]
    mmid_test = [test_sessions, adjacency_data, test_labels]

    with open(out_dir / "frequence.txt", "wb") as f:
        pickle.dump([pos_items, neg_items, weights], f)
    with open(train_path, "wb") as f:
        pickle.dump(mmid_train, f)
    with open(test_path, "wb") as f:
        pickle.dump(mmid_test, f)

    print(f"  saved MMID train/test + frequence.txt to {out_dir}")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("done")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 6")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument(
        "--source-data-dir",
        type=Path,
        default=None,
        help="Optional directory with Step 3 train.txt/test.txt",
    )
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(
        args.dataset,
        source_data_dir=args.source_data_dir,
        backup=not args.no_backup,
        force=args.force,
    )


if __name__ == "__main__":
    main()
