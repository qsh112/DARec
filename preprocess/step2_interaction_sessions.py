"""
Step 2: Interaction filtering and session re-indexing


Input:
  {dataset}_5.json.gz  (under --original-data directory)
  dict/{dataset}/item_final.csv

Output:
  dict/{dataset}/interaction.csv
  dict/{dataset}/session_data.csv
  dict/{dataset}/asin2itemID.csv
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from config import (
    DATASETS,
    DEFAULT_ORIGINAL_DATA,
    DICT_DIR,
    MIN_ITEM_FREQ,
)
from utils import (
    build_interaction_df,
    ensure_dir,
    filter_multi_click_sessions,
    load_json_gz_df,
)


def run(dataset: str, original_data_dir: Path):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    review_path = original_data_dir / f"{dataset}_5.json.gz"
    item_path = DICT_DIR / dataset / "item_final.csv"
    if not review_path.exists():
        raise FileNotFoundError(f"Missing review file: {review_path}")
    if not item_path.exists():
        raise FileNotFoundError(
            f"Missing {item_path}. Run step1_item_metadata.py first."
        )

    print(f"[Step 2] Building sessions for {dataset}")
    review_df = load_json_gz_df(review_path)
    interaction = build_interaction_df(review_df)

    item_final = pd.read_csv(item_path)[["asin", "price_level", "cate"]]
    user_item = interaction.merge(item_final, on="asin", how="left").dropna(axis=0)
    user_item = user_item.sort_values(
        by=["reviewerID", "unixReviewTime"], ascending=[True, True]
    )
    data = filter_multi_click_sessions(user_item)
    data.to_csv(DICT_DIR / dataset / "interaction.csv", index=False)

    # Renumber session / item / category (preprocess2.ipynb)
    data_all = data.rename(
        columns={
            "reviewerID": "sessionID",
            "asin": "itemID",
            "unixReviewTime": "time",
            "price_level": "priceLevel",
            "cate": "category",
        }
    )[["sessionID", "itemID", "priceLevel", "category", "time"]]

    reviewer2session, asin2item, category2id = {}, {}, {}
    session_num = item_num = category_num = 0

    for _, row in data_all.iterrows():
        if row["sessionID"] not in reviewer2session:
            session_num += 1
            reviewer2session[row["sessionID"]] = session_num
        if row["itemID"] not in asin2item:
            item_num += 1
            asin2item[row["itemID"]] = item_num
        if row["category"] not in category2id:
            category_num += 1
            category2id[row["category"]] = category_num

    data_all["sessionID"] = data_all["sessionID"].map(reviewer2session)
    data_all["itemID"] = data_all["itemID"].map(asin2item)
    data_all["priceLevel"] = data_all["priceLevel"].map(int)
    data_all["category"] = data_all["category"].map(category2id)

    item_inter_num = (
        data_all.groupby("itemID")["sessionID"]
        .count()
        .reset_index()
        .rename(columns={"sessionID": "item_num"})
    )
    data_all = data_all.merge(item_inter_num, on="itemID", how="left")
    data_all = data_all[data_all["item_num"] > (MIN_ITEM_FREQ - 1)]
    data_all = data_all[["sessionID", "itemID", "priceLevel", "category", "time"]]

    dict_dir = ensure_dir(DICT_DIR / dataset)
    data_all.to_csv(dict_dir / "session_data.csv", index=False)
    pd.DataFrame(
        {"asin": list(asin2item.keys()), "itemID": list(asin2item.values())}
    ).to_csv(dict_dir / "asin2itemID.csv", index=False)

    print(f"  sessions: {session_num}")
    print(f"  items: {item_num}")
    print(f"  categories: {category_num}")
    print(f"  interactions after filter: {len(data_all)}")
    print(f"  saved to: {dict_dir}")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("done")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 2: sessions")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASETS.keys()),
    )
    parser.add_argument(
        "--original-data",
        type=Path,
        default=DEFAULT_ORIGINAL_DATA,
    )
    args = parser.parse_args()
    run(args.dataset, args.original_data)


if __name__ == "__main__":
    main()
