"""
Shared helpers for MMID data preprocessing.
"""
import gzip
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from config import MIN_CATEGORY_ITEMS, PRICE_LEVEL_NUM


def parse_json_gz(path: Path):
    """Stream-parse a .json.gz file (one JSON object per line)."""
    with gzip.open(path, "rb") as handle:
        for line in handle:
            yield json.loads(line)


def load_json_gz_df(path: Path) -> pd.DataFrame:
    records = {i: row for i, row in enumerate(parse_json_gz(path))}
    return pd.DataFrame.from_dict(records, orient="index")


def is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and "−" in value:
        return True
    try:
        unicodedata.numeric(value)
        return True
    except (TypeError, ValueError):
        return False


def normalize_price(price):
    if is_number(price):
        return float(price)
    if isinstance(price, str) and "−" in price:
        parts = price.replace(" ", "").split("−")
        return (float(parts[0]) + float(parts[1])) / 2
    price_num = str(price).replace("$", "")
    if is_number(price_num):
        return float(price_num)
    return ""


def normalize_category(category):
    if isinstance(category, list) and category:
        return category[-1]
    return ""


def normalize_text(title):
    if title:
        return [title]
    return ""


def normalize_image(image):
    if isinstance(image, list) and image:
        return image[0]
    return ""


def price_level(price, p_min, p_max, level_num=PRICE_LEVEL_NUM):
    denom = p_max - p_min
    if denom == 0 or price == 0:
        return -1
    return int((price - p_min) / denom * level_num) + 1


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_item_metadata(meta_df: pd.DataFrame, blacklist=None) -> pd.DataFrame:
    """Filter and normalize item metadata (Step 1, item side)."""
    item_property = meta_df[
        ["asin", "price", "category", "title", "imageURL", "imageURLHighRes"]
    ].dropna(axis=0)

    if blacklist:
        item_property = item_property[~item_property["asin"].isin(blacklist)]

    item_property = item_property.copy()
    item_property["price_num"] = item_property["price"].map(normalize_price)
    item_property["cate"] = item_property["category"].map(normalize_category)
    item_property["text"] = item_property["title"].map(
        lambda t: normalize_text(t) if t else ""
    )
    item_property["image"] = item_property["imageURLHighRes"].map(normalize_image)

    item_property = item_property[
        (item_property["price_num"] != "")
        & (item_property["cate"] != "")
        & (item_property["text"] != "")
        & (item_property["image"] != "")
    ]
    item_property["price_num"] = item_property["price_num"].astype(float)
    item_property.drop_duplicates(subset=["asin"], keep="first", inplace=True)

    item_data = item_property[["asin", "price_num", "cate", "image", "text"]]

    group_num = (
        item_data.groupby("cate")["asin"]
        .count()
        .reset_index()
        .rename(columns={"asin": "count"})
    )
    group_min = (
        item_data.groupby("cate")["price_num"]
        .min()
        .reset_index()
        .rename(columns={"price_num": "min"})
    )
    group_max = (
        item_data.groupby("cate")["price_num"]
        .max()
        .reset_index()
        .rename(columns={"price_num": "max"})
    )
    group_mean = (
        item_data.groupby("cate")["price_num"]
        .mean()
        .reset_index()
        .rename(columns={"price_num": "mean"})
    )
    group_std = (
        item_data.groupby("cate")["price_num"]
        .std()
        .reset_index()
        .rename(columns={"price_num": "std"})
    )

    item_data = item_data.merge(group_num, on="cate", how="left")
    item_data = item_data.merge(group_min, on="cate", how="left")
    item_data = item_data.merge(group_max, on="cate", how="left")
    item_data = item_data.merge(group_mean, on="cate", how="left")
    item_data = item_data.merge(group_std, on="cate", how="left")

    item_data = item_data[item_data["count"] > MIN_CATEGORY_ITEMS]
    item_data = item_data[item_data["std"] != 0]
    item_data = item_data[
        ["asin", "price_num", "cate", "image", "text", "min", "max", "mean", "std"]
    ]
    item_data["price_level"] = item_data.apply(
        lambda row: price_level(row["price_num"], row["min"], row["max"]), axis=1
    )
    item_final = item_data[item_data["price_level"] != -1][
        ["asin", "price_num", "cate", "image", "text", "price_level"]
    ].reset_index(drop=True)
    return item_final


def build_interaction_df(review_df: pd.DataFrame) -> pd.DataFrame:
    """Build interaction table with session key = reviewerID + timestamp."""
    temp = review_df[["reviewerID", "asin", "unixReviewTime"]].copy()
    temp["reviewerID"] = temp.apply(
        lambda row: f"{row['reviewerID']}{row['unixReviewTime']}", axis=1
    )
    return temp[["reviewerID", "asin", "unixReviewTime"]]


def filter_multi_click_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop sessions with only one click."""
    click_num = (
        df.groupby("reviewerID")["asin"]
        .count()
        .reset_index()
        .rename(columns={"asin": "click_num"})
    )
    merged = df.merge(click_num, on="reviewerID", how="left")
    return merged[merged["click_num"] > 1][
        ["reviewerID", "asin", "unixReviewTime", "price_level", "cate"]
    ]


def process_seqs_no(id_seqs, price_seqs, cate_seqs):
    """Split each session into prefix input and last-item label (no augmentation)."""
    out_seqs, out_price, out_cate, labels = [], [], [], []
    for seq, pri, cat in zip(id_seqs, price_seqs, cate_seqs):
        labels.append(seq[-1])
        out_seqs.append(seq[:-1])
        out_price.append(pri[:-1])
        out_cate.append(cat[:-1])
    return out_seqs, out_price, out_cate, labels
