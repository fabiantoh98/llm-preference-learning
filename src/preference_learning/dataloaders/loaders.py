"""Dataset loading utilities for preference learning.

Handles loading preference datasets from HuggingFace or local cache,
and normalizes them into a consistent format for each training method.

All preference methods expect data with: prompt, chosen, rejected.
Different HuggingFace datasets use different column names for these,
so we normalize them here.
"""

from pathlib import Path

from datasets import Dataset, load_dataset, load_from_disk
from pydantic import BaseModel, Field

from preference_learning.config import ExperimentConfig


# Maps known dataset names to their column name conventions
DATASET_COLUMN_MAP: dict[str, dict[str, str]] = {
    "Intel/orca_dpo_pairs": {
        "prompt": "question",
        "chosen": "chosen",
        "rejected": "rejected",
    },
    "Anthropic/hh-rlhf": {
        "prompt": "chosen",
        "chosen": "chosen",
        "rejected": "rejected",
    },
    "argilla/ultrafeedback-binarized-preferences": {
        "prompt": "prompt",
        "chosen": "chosen",
        "rejected": "rejected",
    },
}


class DatasetInfo(BaseModel):
    """Metadata about a loaded dataset.

    Attributes:
        name: Dataset name or path.
        num_samples: Number of samples loaded.
        columns: Column names in the dataset.
        source: Whether loaded from "huggingface" or "local".
    """

    name: str
    num_samples: int = Field(ge=0)
    columns: list[str]
    source: str


def load_preference_dataset(config: ExperimentConfig) -> tuple[Dataset, DatasetInfo]:
    """Load a preference dataset based on experiment config.

    Loads from HuggingFace Hub (online mode) or local disk (offline mode),
    then normalizes column names to: prompt, chosen, rejected.

    Args:
        config: Experiment configuration with dataset and mode settings.

    Returns:
        Tuple of (normalized Dataset, DatasetInfo metadata).

    Raises:
        FileNotFoundError: If local dataset path doesn't exist in offline mode.
        ValueError: If dataset columns cannot be mapped to expected format.
    """
    dataset_path = config.get_dataset_path()

    if config.mode == "offline":
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Local dataset not found: {path}. "
                "Run scripts/download_datasets.py first."
            )
        dataset = load_from_disk(str(path))
    else:
        dataset = load_dataset(config.dataset.name, split=config.dataset.split)

    if config.dataset.max_samples is not None:
        dataset = dataset.select(range(min(config.dataset.max_samples, len(dataset))))

    dataset = _normalize_columns(dataset, config.dataset.name)

    info = DatasetInfo(
        name=config.dataset.name,
        num_samples=len(dataset),
        columns=dataset.column_names,
        source="local" if config.mode == "offline" else "huggingface",
    )

    return dataset, info


def _normalize_columns(dataset: Dataset, dataset_name: str) -> Dataset:
    """Normalize dataset columns to standard format: prompt, chosen, rejected.

    Different datasets use different column names. This function maps them
    to a consistent format that all trainers expect.

    Args:
        dataset: Raw dataset with original column names.
        dataset_name: Name of the dataset (used to look up column mapping).

    Returns:
        Dataset with standardized column names.

    Raises:
        ValueError: If required columns are missing and no mapping is found.
    """
    required = {"prompt", "chosen", "rejected"}
    current = set(dataset.column_names)

    if required.issubset(current):
        return dataset

    if dataset_name in DATASET_COLUMN_MAP:
        col_map = DATASET_COLUMN_MAP[dataset_name]
        rename_map = {}
        for target, source in col_map.items():
            if source != target and source in current:
                rename_map[source] = target
        if rename_map:
            dataset = dataset.rename_columns(rename_map)
        return dataset

    raise ValueError(
        f"Dataset '{dataset_name}' has columns {dataset.column_names}, "
        f"but expected {required}. Add a mapping to DATASET_COLUMN_MAP "
        "or rename columns manually."
    )


def download_and_save_dataset(
    dataset_name: str,
    save_path: str | Path,
    split: str = "train",
    max_samples: int | None = None,
) -> DatasetInfo:
    """Download a dataset from HuggingFace and save locally for offline use.

    Args:
        dataset_name: HuggingFace dataset identifier.
        save_path: Local path to save the dataset.
        split: Dataset split to download.
        max_samples: Maximum number of samples to save (None for all).

    Returns:
        DatasetInfo with metadata about the saved dataset.
    """
    print(f"Downloading {dataset_name} (split={split})...")
    dataset = load_dataset(dataset_name, split=split)

    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(save_path))
    print(f"Saved {len(dataset)} samples to {save_path}")

    return DatasetInfo(
        name=dataset_name,
        num_samples=len(dataset),
        columns=dataset.column_names,
        source="huggingface",
    )
