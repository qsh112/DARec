import argparse
import shutil
import urllib.request
from pathlib import Path

from model_paths import (
    BERT_DIR,
    GOOGLENET_URL,
    GOOGLENET_WEIGHTS,
    MODELS_DIR,
    PREPROCESS_DIR,
)
from utils import ensure_dir

def download_googlenet():
    ensure_dir(MODELS_DIR)
    if GOOGLENET_WEIGHTS.exists():
        print(f"googlenet weights exist: {GOOGLENET_WEIGHTS}")
        return
    print(f"downloading GoogLeNet -> {GOOGLENET_WEIGHTS}")
    urllib.request.urlretrieve(GOOGLENET_URL, GOOGLENET_WEIGHTS)
    print("done")


def download_bert():
    if (BERT_DIR / "config.json").exists():
        print(f"BERT exists: {BERT_DIR}")
        return
    print(f"downloading bert-base-uncased -> {BERT_DIR}")
    ensure_dir(BERT_DIR)
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="bert-base-uncased",
            local_dir=str(BERT_DIR),
            local_dir_use_symlinks=False,
        )
    except ImportError:
        from transformers import BertModel, BertTokenizer
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        model = BertModel.from_pretrained("bert-base-uncased")
        tokenizer.save_pretrained(BERT_DIR)
        model.save_pretrained(BERT_DIR)
    print("done")


def main():
    parser = argparse.ArgumentParser(description="Setup local pretrained models")
    parser.add_argument("--skip-bert", action="store_true")
    parser.add_argument("--skip-googlenet", action="store_true")
    args = parser.parse_args()

    if not args.skip_googlenet:
        download_googlenet()
    if not args.skip_bert:
        download_bert()
    print(f"\nModels directory: {MODELS_DIR}")


if __name__ == "__main__":
    main()
