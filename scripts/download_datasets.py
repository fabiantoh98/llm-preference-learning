"""Download preference datasets from HuggingFace for offline use.

Run this once with stable internet. Datasets are saved to ./data/
and can be loaded offline afterwards.

Usage:
    python scripts/download_datasets.py              # download default (orca_dpo)
    python scripts/download_datasets.py --all         # download all datasets
    python scripts/download_datasets.py --max 1000    # limit samples per dataset
"""

import argparse
from pathlib import Path

from preference_learning.dataloaders.loaders import download_and_save_dataset

DATASETS = {
    "Intel/orca_dpo_pairs": {
        "save_path": "./data/orca_dpo",
        "split": "train",
        "description": "Code and reasoning preferences (~12k samples)",
    },
    "Anthropic/hh-rlhf": {
        "save_path": "./data/hh_rlhf",
        "split": "train",
        "description": "Helpful/harmless preferences (~170k samples)",
    },
    "argilla/ultrafeedback-binarized-preferences": {
        "save_path": "./data/ultrafeedback",
        "split": "train_prefs",
        "description": "General preferences (~60k samples)",
    },
}


def main() -> None:
    """Parse arguments and download requested datasets."""
    parser = argparse.ArgumentParser(description="Download preference datasets")
    parser.add_argument(
        "--all", action="store_true", help="Download all datasets"
    )
    parser.add_argument(
        "--dataset", type=str, choices=list(DATASETS.keys()),
        help="Download a specific dataset"
    )
    parser.add_argument(
        "--max", type=int, default=None,
        help="Maximum samples per dataset (useful for testing)"
    )
    args = parser.parse_args()

    if args.all:
        targets = DATASETS
    elif args.dataset:
        targets = {args.dataset: DATASETS[args.dataset]}
    else:
        default = "Intel/orca_dpo_pairs"
        targets = {default: DATASETS[default]}
        print(f"No dataset specified, downloading default: {default}")
        print("Use --all for all datasets, or --dataset <name> for a specific one.\n")

    for name, meta in targets.items():
        print(f"\n{'='*60}")
        print(f"Dataset: {name}")
        print(f"Description: {meta['description']}")
        print(f"Save path: {meta['save_path']}")
        print(f"{'='*60}")

        info = download_and_save_dataset(
            dataset_name=name,
            save_path=meta["save_path"],
            split=meta["split"],
            max_samples=args.max,
        )
        print(f"Done: {info.num_samples} samples, columns: {info.columns}")

    print("\nAll downloads complete. You can now train offline with mode: 'offline'")


if __name__ == "__main__":
    main()
