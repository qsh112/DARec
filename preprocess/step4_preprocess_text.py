import argparse

import numpy as np
import torch
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR, TEXT_BATCH_SIZE
from load_bert import load_bert


def run(dataset: str, batch_size: int = TEXT_BATCH_SIZE):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    data_dir = DATASETS_DIR / dataset
    asin_list = np.load(data_dir / "asinlist.npy", allow_pickle=True)
    id2text = np.load(data_dir / "id2text.npy", allow_pickle=True).item()
    texts = [" ".join(id2text[asin]) for asin in asin_list]

    tokenizer, bert = load_bert()

    embeddings = []
    num_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_idx in tqdm(range(num_batches), desc="text batches"):
        batch_text = texts[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        inputs = tokenizer(
            batch_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=200,
        )
        with torch.no_grad():
            outputs = bert(inputs["input_ids"])
        embeddings.extend(outputs.pooler_output.tolist())

    np.save(data_dir / "textMatrix.npy", embeddings)
    print(f"[Step 4b] saved {len(embeddings)} text vectors -> {data_dir / 'textMatrix.npy'}")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 4b: text features")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--batch-size", type=int, default=TEXT_BATCH_SIZE)
    args = parser.parse_args()
    run(args.dataset, args.batch_size)


if __name__ == "__main__":
    main()
