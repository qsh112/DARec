# DARec

We provide **preprocessed datasets** for three Amazon Review categories (`Cell_Phones_and_Accessories`, `Grocery_and_Gourmet_Food`, `Sports_and_Outdoors`). They are ready for training with `main.py` and include session splits, co-occurrence graphs, and multimodal feature matrices — no need to run the preprocessing pipeline unless you want to reproduce from raw Amazon data.

## Repository Layout

**Included in this repository**

- `main.py`, `model.py`, `util.py` — training entry point, model, and data loading
- `preprocess/` — preprocessing scripts and `googlenet_pytorch/` (weights under `preprocess/models/` are not included; download separately)
- `environment.yml` — Conda environment
- `README.md`

**Not included** (download or generate locally)

- `datasets/` — our preprocessed data: [http://jmcauley.ucsd.edu/data/amazon/](http://jmcauley.ucsd.edu/data/amazon/)
- `preprocess/models/` — BERT and GoogLeNet weights
- `preprocess/originalData/` — Amazon raw data (only needed if rebuilding datasets)

## Usage

**Environment** — Create the Conda environment from `environment.yml`. Full preprocessing also requires pretrained BERT and GoogLeNet weights; use `preprocess/setup_models.py` to fetch them, or download manually:

- **GoogLeNet** (PyTorch ImageNet weights): [https://download.pytorch.org/models/googlenet-1378be20.pth](https://download.pytorch.org/models/googlenet-1378be20.pth) → save as `preprocess/models/googlenet-1378be20.pth`
- **BERT** (`bert-base-uncased`): [https://huggingface.co/bert-base-uncased](https://huggingface.co/bert-base-uncased) → save under `preprocess/models/bert-base-uncased/`

**Data** — Download the preprocessed datasets from [http://jmcauley.ucsd.edu/data/amazon/](http://jmcauley.ucsd.edu/data/amazon/) and extract them under `datasets/`. To rebuild from scratch, place Amazon metadata and review files in `preprocess/originalData/` and use the scripts under `preprocess/`.

**Training** — Run `main.py` from the project root. Use `--help` for available options.

## Notes

This repository contains source code and configuration only. The preprocessed datasets, pretrained weights, and raw Amazon data are distributed separately and must be downloaded locally.
