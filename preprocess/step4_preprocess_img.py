import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR, IMG_BATCH_SIZE
from googlenet_pytorch import GoogLeNet


def run(dataset: str, batch_size: int = IMG_BATCH_SIZE):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    data_dir = DATASETS_DIR / dataset
    image_dir = data_dir / "img"
    asin_list = np.load(data_dir / "asinlist.npy", allow_pickle=True)
    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image folder not found: {image_dir}\n"
            "Download product images first (run step4_download_images.py after Step 3)."
        )

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    model = GoogLeNet.from_pretrained("googlenet")

    embeddings, good_asins, errors = [], [], []
    num_batches = (len(asin_list) + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="image batches"):
        batch_asins = asin_list[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        tensors = []
        batch_good = []
        for asin in batch_asins:
            img_path = image_dir / f"{asin}.jpg"
            try:
                image = Image.open(img_path)
                if image.mode != "RGB":
                    image = image.convert("RGB")
                tensors.append(preprocess(image))
                batch_good.append(asin)
            except Exception:
                errors.append(asin)
        if not tensors:
            continue
        features = model.extract_features(torch.Tensor([t.tolist() for t in tensors]))
        embeddings.extend(features.tolist())
        good_asins.extend(batch_good)

    np.save(data_dir / "imgMatrix.npy", embeddings)
    print(f"[Step 4a] saved {len(embeddings)} image vectors -> {data_dir / 'imgMatrix.npy'}")
    if errors:
        print(f"  skipped {len(errors)} images")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 4a: image features")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--batch-size", type=int, default=IMG_BATCH_SIZE)
    args = parser.parse_args()
    run(args.dataset, args.batch_size)


if __name__ == "__main__":
    main()
