"""
Step 4c: Image -> pseudo text via ImageNet class labels.

Output: datasets/{dataset}/img2text.npy
"""
import argparse

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR, IMG2TEXT_TOP_K
from load_googlenet_tv import imagenet_classes, load_torchvision_googlenet


def run(dataset: str, top_k: int = IMG2TEXT_TOP_K):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    classes = imagenet_classes()
    data_dir = DATASETS_DIR / dataset
    image_dir = data_dir / "img"
    asin_list = np.load(data_dir / "asinlist.npy", allow_pickle=True)

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    class_net = load_torchvision_googlenet()

    img2text, errors = {}, []
    for asin in tqdm(asin_list, desc="img2text"):
        img_path = image_dir / f"{asin}.jpg"
        try:
            image = Image.open(img_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
            tensor = preprocess(image).unsqueeze(0)
            with torch.no_grad():
                logits = class_net(tensor)
            _, indices = torch.sort(logits, descending=True)
            img2text[asin] = " ".join(classes[indices[0][i]] for i in range(top_k))
        except Exception:
            errors.append(asin)

    np.save(data_dir / "img2text.npy", img2text)
    print(f"[Step 4c] saved img2text -> {data_dir / 'img2text.npy'}")
    if errors:
        print(f"  skipped {len(errors)} images")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 4c: img2text")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--top-k", type=int, default=IMG2TEXT_TOP_K)
    args = parser.parse_args()
    run(args.dataset, args.top_k)


if __name__ == "__main__":
    main()
