from pathlib import Path

PREPROCESS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PREPROCESS_DIR.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
DICT_DIR = PREPROCESS_DIR / "dict"

DEFAULT_ORIGINAL_DATA = PREPROCESS_DIR / "originalData"

DATASETS = {
    "Cell_Phones_and_Accessories": {"n_node": 8614},
    "Grocery_and_Gourmet_Food": {"n_node": 11638},
    "Sports_and_Outdoors": {"n_node": 18796},
}

PRICE_LEVEL_NUM = 99
SESSION_MAX_LEN = 20
MIN_SESSION_LEN = 2
MIN_ITEM_FREQ = 5
MIN_CATEGORY_ITEMS = 5
TRAIN_RATIO = 0.9

PCA_DIM = 64
IMG_BATCH_SIZE = 512
TEXT_BATCH_SIZE = 100
IMG2TEXT_TOP_K = 2

COOCCUR_TOP_K = 100
COOCCUR_NUM_NEGATIVES = 100
COOCCUR_RANDOM_SEED = 2024

ITEM_BLACKLIST = {
    "Cell_Phones_and_Accessories": ["B0187XZOUC", "B00M4G42W0"],
    "Sports_and_Outdoors": [
        "B00R58SRYQ", "B00E9A52YQ", "B00HPT7IF4", "B004EPXXQU", "B004ELBRK8",
        "B00DVOLLKA", "B011RTEN8C", "B00PBEHHAG", "B009TNKXRO", "B00CP6AML4",
    ],
    "Grocery_and_Gourmet_Food": [],
}

MATRIX_NAMES = ["imgMatrix", "textMatrix", "imgTextMatrix", "textImgMatrix"]
