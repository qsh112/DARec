import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATASETS,
    DATASETS_DIR,
    DICT_DIR,
    MIN_SESSION_LEN,
    SESSION_MAX_LEN,
    TRAIN_RATIO,
)
from utils import ensure_dir, process_seqs_no


def _aggregate_sessions(df):
    sess_all, price_all, cate_all = {}, {}, {}
    for _, row in df.iterrows():
        sid = row["sessionID"]
        if sid not in sess_all:
            sess_all[sid] = []
            price_all[sid] = []
            cate_all[sid] = []
        sess_all[sid].append(row["itemID"])
        price_all[sid].append(row["priceLevel"])
        cate_all[sid].append(row["category"])
    return sess_all, price_all, cate_all


def _split_sessions(sess_all, price_all, cate_all):
    tra_sess, tes_sess = {}, {}
    tra_price, tes_price = {}, {}
    tra_cate, tes_cate = {}, {}

    split_num = int(max(sess_all.keys()) * TRAIN_RATIO)
    for sid in sess_all:
        seq = sess_all[sid][:SESSION_MAX_LEN]
        pri = price_all[sid][:SESSION_MAX_LEN]
        cat = cate_all[sid][:SESSION_MAX_LEN]
        if len(seq) < MIN_SESSION_LEN:
            continue
        if sid < split_num:
            tra_sess[sid] = seq
            tra_price[sid] = pri
            tra_cate[sid] = cat
        else:
            tes_sess[sid] = seq
            tes_price[sid] = pri
            tes_cate[sid] = cat
    return tra_sess, tes_sess, tra_price, tes_price, tra_cate, tes_cate


def _encode_train(tra_sess, tra_price, tra_cate):
    item_dict, price_dict, cate_dict = {}, {}, {}
    item_price, item_cate = {}, {}
    item_ctr = price_ctr = cate_ctr = 1

    train_seqs, train_price, train_cate = [], [], []
    for sid in tra_sess:
        outseq, pri_out, cate_out = [], [], []
        for item_id, price_id, cate_id in zip(
            tra_sess[sid], tra_price[sid], tra_cate[sid]
        ):
            if item_id not in item_dict:
                item_dict[item_id] = item_ctr
                item_ctr += 1
            if price_id not in price_dict:
                price_dict[price_id] = price_ctr
                price_ctr += 1
            if cate_id not in cate_dict:
                cate_dict[cate_id] = cate_ctr
                cate_ctr += 1

            new_item = item_dict[item_id]
            new_price = price_dict[price_id]
            new_cate = cate_dict[cate_id]
            outseq.append(new_item)
            pri_out.append(new_price)
            cate_out.append(new_cate)
            item_price[new_item] = new_price
            item_cate[new_item] = new_cate

        if len(outseq) < MIN_SESSION_LEN:
            continue
        train_seqs.append(outseq)
        train_price.append(pri_out)
        train_cate.append(cate_out)

    return (
        train_seqs,
        train_price,
        train_cate,
        item_dict,
        price_dict,
        cate_dict,
        item_price,
        item_cate,
    )


def _encode_test(tes_sess, tes_price, tes_cate, item_dict, price_dict, cate_dict):
    test_seqs, test_price, test_cate = [], [], []
    for sid in tes_sess:
        outseq, pri_out, cate_out = [], [], []
        for item_id, price_id, cate_id in zip(
            tes_sess[sid], tes_price[sid], tes_cate[sid]
        ):
            if item_id not in item_dict:
                continue
            outseq.append(item_dict[item_id])
            pri_out.append(price_dict[price_id])
            cate_out.append(cate_dict[cate_id])
        if len(outseq) < MIN_SESSION_LEN:
            continue
        test_seqs.append(outseq)
        test_price.append(pri_out)
        test_cate.append(cate_out)
    return test_seqs, test_price, test_cate


def run(dataset: str):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    session_path = DICT_DIR / dataset / "session_data.csv"
    asin2item_path = DICT_DIR / dataset / "asin2itemID.csv"
    id2text_path = DICT_DIR / dataset / "id2text.npy"
    if not session_path.exists():
        raise FileNotFoundError(
            f"Missing {session_path}. Run step2_interaction_sessions.py first."
        )

    print(f"[Step 3] Splitting dataset for {dataset}")
    df = pd.read_csv(session_path)
    sess_all, price_all, cate_all = _aggregate_sessions(df)
    tra_sess, tes_sess, tra_price, tes_price, tra_cate, tes_cate = _split_sessions(
        sess_all, price_all, cate_all
    )

    (
        tra_seqs,
        tra_pri,
        tra_cat,
        item_dict,
        price_dict,
        cate_dict,
        item_price,
        item_cate,
    ) = _encode_train(tra_sess, tra_price, tra_cate)
    tes_seqs, tes_pri, tes_cat = _encode_test(
        tes_sess, tes_price, tes_cate, item_dict, price_dict, cate_dict
    )

    tr_seqs, tr_pri, tr_cat, tr_labs = process_seqs_no(tra_seqs, tra_pri, tra_cat)
    te_seqs, te_pri, te_cat, te_labs = process_seqs_no(tes_seqs, tes_pri, tes_cat)

    price_list = (
        pd.DataFrame({"id": list(item_price.keys()), "price": list(item_price.values())})
        .sort_values("id")["price"]
        .tolist()
    )
    cate_list = (
        pd.DataFrame({"id": list(item_cate.keys()), "cate": list(item_cate.values())})
        .sort_values("id")["cate"]
        .tolist()
    )

    train_blob = (tr_seqs, tr_pri, tr_cat, price_list, cate_list, tr_labs)
    test_blob = (te_seqs, te_pri, te_cat, price_list, cate_list, te_labs)

    out_dir = ensure_dir(DATASETS_DIR / dataset)
    with open(out_dir / "train.txt", "wb") as f:
        pickle.dump(train_blob, f)
    with open(out_dir / "test.txt", "wb") as f:
        pickle.dump(test_blob, f)

    # asin list aligned with renumbered item IDs (for multimodal extraction)
    asin2old = pd.read_csv(asin2item_path).rename(columns={"itemID": "old"})
    old2new = pd.DataFrame({"old": list(item_dict.keys()), "new": list(item_dict.values())})
    asin2new = asin2old.merge(old2new, on="old", how="left").dropna()
    asin2new = asin2new.sort_values("new")
    np.save(out_dir / "asinlist.npy", asin2new["asin"].tolist())

    if id2text_path.exists():
        np.save(out_dir / "id2text.npy", np.load(id2text_path, allow_pickle=True))

    id2image_path = DICT_DIR / dataset / "id2imageURL.npy"
    if id2image_path.exists():
        np.save(out_dir / "id2imageURL.npy", np.load(id2image_path, allow_pickle=True))

    print(f"  train sessions: {len(tr_seqs)}")
    print(f"  test sessions: {len(te_seqs)}")
    print(f"  items: {len(price_list)}")
    print(f"  saved split train/test to: {out_dir}")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("done")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 3: split dataset")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASETS.keys()),
    )
    args = parser.parse_args()
    run(args.dataset)


if __name__ == "__main__":
    main()
