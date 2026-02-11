"""Configuration management for preference learning experiments.

Loads YAML config files and provides a unified interface for accessing
training parameters, model paths, and online/offline mode settings.
Uses Pydantic for validation and type coercion.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Model configuration.

    Attributes:
        name: HuggingFace model name or identifier.
        local_path: Path to locally cached model (used in offline mode).
    """

    name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    local_path: str = "./models/tinyllama"


class DatasetConfig(BaseModel):
    """Dataset configuration.

    Attributes:
        name: HuggingFace dataset name or identifier.
        local_path: Path to locally cached dataset (used in offline mode).
        split: Dataset split to use.
        max_samples: Maximum number of samples to load (None for all).
    """

    name: str = "Intel/orca_dpo_pairs"
    local_path: str = "./data/orca_dpo"
    split: str = "train"
    max_samples: int | None = None


class LoraConfig(BaseModel):
    """LoRA adapter configuration.

    Attributes:
        r: Rank of the low-rank decomposition.
        lora_alpha: Scaling factor for LoRA weights.
        lora_dropout: Dropout probability for LoRA layers.
        target_modules: Model modules to apply LoRA to.
    """

    r: int = Field(default=8, ge=1, description="Rank must be >= 1")
    lora_alpha: int = Field(default=16, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]


class WandbConfig(BaseModel):
    """Weights & Biases configuration.

    Attributes:
        enabled: Whether to use W&B logging.
        mode: W&B mode - "online", "offline", or "disabled".
        project: W&B project name.
        run_name: Name for this specific run (None for auto-generated).
    """

    enabled: bool = True
    mode: Literal["online", "offline", "disabled"] = "offline"
    project: str = "preference-learning"
    run_name: str | None = None


class TrainingConfig(BaseModel):
    """Training hyperparameters.

    Attributes:
        num_epochs: Number of training epochs.
        batch_size: Training batch size per device.
        learning_rate: Optimizer learning rate.
        max_length: Maximum sequence length.
        max_prompt_length: Maximum prompt length (for preference methods).
        gradient_accumulation_steps: Number of gradient accumulation steps.
        warmup_ratio: Warmup ratio for learning rate scheduler.
        bf16: Whether to use bfloat16 mixed precision.
        output_dir: Directory to save model checkpoints.
    """

    num_epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0)
    max_length: int = Field(default=512, ge=1)
    max_prompt_length: int = Field(default=256, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    bf16: bool = True
    output_dir: str = "./outputs"


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration.

    Attributes:
        mode: "online" or "offline" - controls where models/data are loaded from.
        model: Model configuration.
        dataset: Dataset configuration.
        lora: LoRA adapter configuration.
        wandb: Weights & Biases configuration.
        training: Training hyperparameters.
    """

    mode: Literal["online", "offline"] = "offline"
    model: ModelConfig = ModelConfig()
    dataset: DatasetConfig = DatasetConfig()
    lora: LoraConfig = LoraConfig()
    wandb: WandbConfig = WandbConfig()
    training: TrainingConfig = TrainingConfig()

    def get_model_path(self) -> str:
        """Returns model path based on online/offline mode.

        Returns:
            HuggingFace model name (online) or local path (offline).
        """
        if self.mode == "offline":
            return self.model.local_path
        return self.model.name

    def get_dataset_path(self) -> str:
        """Returns dataset path based on online/offline mode.

        Returns:
            HuggingFace dataset name (online) or local path (offline).
        """
        if self.mode == "offline":
            return self.dataset.local_path
        return self.dataset.name


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load experiment configuration from a YAML file.

    Reads a YAML config file and creates an ExperimentConfig with the
    specified values, using defaults for any missing fields. Pydantic
    validates all values and coerces types automatically.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        ExperimentConfig populated from the YAML file.

    Raises:
        FileNotFoundError: If the config file does not exist.
        pydantic.ValidationError: If config values fail validation.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(**raw)
