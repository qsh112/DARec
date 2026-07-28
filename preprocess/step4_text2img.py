import argparse
import random
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.jax_utils import replicate
from flax.training.common_utils import shard_prng_key
from PIL import Image
from tqdm import tqdm

from config import DATASETS, DATASETS_DIR
from utils import ensure_dir

DALLE_MODEL = "dalle-mini/dalle-mini/mega-1-fp16:latest"
VQGAN_REPO = "dalle-mini/vqgan_imagenet_f16_16384"
VQGAN_COMMIT_ID = "e93a26e7707683d349bf5d5c41c5b0ef69b677a9"


def run(dataset: str, batch_size: int = 50):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    data_dir = DATASETS_DIR / dataset
    asin_list = np.load(data_dir / "asinlist.npy", allow_pickle=True)
    id2text = np.load(data_dir / "id2text.npy", allow_pickle=True).item()
    text_list = [" ".join(id2text[asin]) for asin in asin_list]
    out_dir = ensure_dir(data_dir / "textImg")

    from dalle_mini import DalleBart, DalleBartProcessor
    from vqgan_jax.modeling_flax_vqgan import VQModel

    print(f"[Step 4f] Generating pseudo images for {dataset} -> {out_dir}")
    start = time.time()

    model, params = DalleBart.from_pretrained(
        DALLE_MODEL, revision=None, dtype=jnp.float16, _do_init=False
    )
    vqgan, vqgan_params = VQModel.from_pretrained(
        VQGAN_REPO, revision=VQGAN_COMMIT_ID, _do_init=False
    )
    params = replicate(params)
    vqgan_params = replicate(vqgan_params)
    processor = DalleBartProcessor.from_pretrained(DALLE_MODEL, revision=None)

    @partial(jax.pmap, axis_name="batch", static_broadcasted_argnums=(3, 4, 5, 6))
    def p_generate(tokenized_prompt, key, params, top_k, top_p, temperature, condition_scale):
        return model.generate(
            **tokenized_prompt,
            prng_key=key,
            params=params,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            condition_scale=condition_scale,
        )

    @partial(jax.pmap, axis_name="batch")
    def p_decode(indices, params):
        return vqgan.decode_code(indices, params=params)

    key = jax.random.PRNGKey(random.randint(0, 2**32 - 1))
    cond_scale = 10.0
    num_batches = (len(text_list) + batch_size - 1) // batch_size
    total = 0

    for batch_idx in tqdm(range(num_batches), desc="text2img"):
        batch_asins = asin_list[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        prompts = text_list[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        tokenized_prompt = replicate(processor(prompts))
        key, subkey = jax.random.split(key)
        encoded = p_generate(
            tokenized_prompt, shard_prng_key(subkey), params,
            None, None, None, cond_scale,
        )
        encoded = encoded.sequences[..., 1:]
        decoded = p_decode(encoded, vqgan_params)
        decoded = decoded.clip(0.0, 1.0).reshape((-1, 256, 256, 3))
        for asin, arr in zip(batch_asins, decoded):
            Image.fromarray(np.asarray(arr * 255, dtype=np.uint8)).save(out_dir / f"{asin}.jpg")
            total += 1

    print(f"  generated {total} images in {time.time() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="MMID preprocess Step 4f: text2img")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()
    run(args.dataset, args.batch_size)


if __name__ == "__main__":
    main()
