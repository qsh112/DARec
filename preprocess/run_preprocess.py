import argparse
import importlib
import sys
from pathlib import Path

PREPROCESS_DIR = Path(__file__).resolve().parent
if str(PREPROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESS_DIR))

from config import DATASETS, DEFAULT_ORIGINAL_DATA

STEPS = {
    1: "step1_item_metadata",
    2: "step2_interaction_sessions",
    3: "step3_split_dataset",
    "4-0": "step4_download_images",
    "4a": "step4_preprocess_img",
    "4b": "step4_preprocess_text",
    "4c": "step4_img2text",
    "4d": "step4_preprocess_imgtext",
    "4f": "step4_text2img",
    "4e": "step4_preprocess_textimg",
    5: "step5_pca",
    6: "step6_mmid_convert",
}

STEP_ALIASES = {
    "1-3": [1, 2, 3],
    "4": ["4-0", "4a", "4b", "4c", "4d", "4f", "4e"],
    "5-6": [5, 6],
    "full": [1, 2, 3, "4-0", "4a", "4b", "4c", "4d", "4f", "4e", 5, 6],
}


def _parse_steps(spec: str):
    if spec in STEP_ALIASES:
        return STEP_ALIASES[spec]
    result = []
    for part in spec.split(","):
        part = part.strip()
        if part in STEP_ALIASES:
            result.extend(STEP_ALIASES[part])
        elif part in STEPS:
            result.append(part)
        elif "-" in part and part[0].isdigit():
            left, right = part.split("-", 1)
            if left.isdigit() and right.isdigit():
                result.extend(range(int(left), int(right) + 1))
            else:
                result.append(part)
        else:
            result.append(int(part) if part.isdigit() else part)
    return result


def _run_step(module_name: str, dataset: str, extra_kwargs: dict):
    module = importlib.import_module(module_name)
    if module_name in ("step1_item_metadata", "step2_interaction_sessions"):
        module.run(dataset, extra_kwargs["original_data"])
    elif module_name == "step6_mmid_convert":
        module.run(
            dataset,
            backup=extra_kwargs.get("backup", True),
            force=extra_kwargs.get("force", False),
        )
    else:
        module.run(dataset)


def main():
    parser = argparse.ArgumentParser(
        description="Run MMID preprocessing from Amazon raw data"
    )
    parser.add_argument("--dataset", choices=list(DATASETS.keys()))
    parser.add_argument("--all", action="store_true", help="Run for all three datasets")
    parser.add_argument(
        "--steps",
        default="full",
        help="Step ids or aliases: full, 1-3, 4, 5-6, or comma list like 1,2,3,4-0,4a,...",
    )
    parser.add_argument(
        "--original-data",
        type=Path,
        default=None,
        help="Directory with meta_*.json.gz and *_5.json.gz",
    )
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--force", action="store_true", help="Force Step 6 on MMID-format data")
    args = parser.parse_args()

    if not args.dataset and not args.all:
        parser.error("Provide --dataset or --all")

    datasets = list(DATASETS.keys()) if args.all else [args.dataset]
    steps = _parse_steps(args.steps)
    extra = {
        "original_data": args.original_data or DEFAULT_ORIGINAL_DATA,
        "backup": not args.no_backup,
        "force": args.force,
    }

    for dataset in datasets:
        print(f"\n{'=' * 60}\nDataset: {dataset}\n{'=' * 60}")
        for step in steps:
            module_name = STEPS[step]
            print(f"\n>>> Step {step}: {module_name}")
            _run_step(module_name, dataset, extra)

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
