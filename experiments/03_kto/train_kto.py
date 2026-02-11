"""KTO (Kahneman-Tversky Optimization) training script.

KTO learns from binary feedback (thumbs up/down) instead of pairwise
comparisons. Based on prospect theory, it treats gains and losses
asymmetrically - penalizing bad outputs more than rewarding good ones.

Usage:
    cd llm-preference-learning
    uv run python experiments/03_kto/train_kto.py
"""

import gc
import sys
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from transformers import TrainerCallback
from trl import KTOConfig, KTOTrainer

from preference_learning.config import load_config
from preference_learning.dataloaders.loaders import load_preference_dataset
from preference_learning.utils.helpers import (

    get_device_info,
    load_model_with_lora,
    load_tokenizer,
    setup_wandb,
)

EXPERIMENT_DIR = Path(__file__).parent
CONFIG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else EXPERIMENT_DIR / "config.yaml"

class CudaCacheCallback(TrainerCallback):
    """Clears CUDA cache each step to prevent memory fragmentation growth."""

    def on_step_end(self, args, state, control, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()


def convert_pairwise_to_binary(dataset: Dataset) -> Dataset:
    """Convert pairwise preference data to binary KTO format.

    Each pairwise sample (prompt, chosen, rejected) becomes two binary
    samples: one positive (chosen, label=True) and one negative
    (rejected, label=False).

    Args:
        dataset: Dataset with prompt, chosen, rejected columns.

    Returns:
        New dataset with prompt, completion, label columns.
    """
    prompts = []
    completions = []
    labels = []

    for row in dataset:
        prompts.append(row["prompt"])
        completions.append(row["chosen"])
        labels.append(True)

        prompts.append(row["prompt"])
        completions.append(row["rejected"])
        labels.append(False)

    return Dataset.from_dict({
        "prompt": prompts,
        "completion": completions,
        "label": labels,
    })


def main() -> None:
    """Run KTO training pipeline."""
    # Step 1: Check device
    device_info = get_device_info()
    print(f"Device: {device_info['device_name']}")
    if device_info["cuda_available"]:
        print(f"VRAM: {device_info['vram_gb']} GB")

    # Step 2: Load config
    config = load_config(CONFIG_PATH)
    print(f"\nMode: {config.mode}")
    print(f"Model: {config.get_model_path()}")
    print(f"Dataset: {config.get_dataset_path()}")

    # Step 3: Load KTO-specific params from config
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    beta = raw_config.get("beta", 0.1)
    desirable_weight = raw_config.get("desirable_weight", 1.0)
    undesirable_weight = raw_config.get("undesirable_weight", 1.0)
    print(f"KTO beta: {beta}")
    print(f"Desirable weight: {desirable_weight}")
    print(f"Undesirable weight: {undesirable_weight}")

    # Step 4: Setup W&B
    setup_wandb(config, method_name="kto")

    # Step 5: Load tokenizer and model
    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(config)

    print("Loading model with LoRA...")
    model = load_model_with_lora(config)

    # Step 6: Load and convert dataset
    print("\nLoading dataset...")
    dataset, dataset_info = load_preference_dataset(config)
    print(f"Loaded {dataset_info.num_samples} pairwise samples from {dataset_info.source}")

    # Convert pairwise (prompt/chosen/rejected) to binary (prompt/completion/label)
    kto_dataset = convert_pairwise_to_binary(dataset)
    num_positive = sum(1 for label in kto_dataset["label"] if label)
    num_negative = len(kto_dataset) - num_positive
    print(f"Converted to {len(kto_dataset)} binary samples: "
          f"{num_positive} positive, {num_negative} negative")

    # Step 7: Configure KTO trainer
    kto_config = KTOConfig(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_epochs,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_length,
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
        warmup_ratio=config.training.warmup_ratio,
        bf16=config.training.bf16,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="wandb" if config.wandb.enabled else "none",
    )

    # Step 8: Create KTO trainer
    trainer = KTOTrainer(
        model=model,
        args=kto_config,
        train_dataset=kto_dataset,
        processing_class=tokenizer,
        callbacks=[CudaCacheCallback()],
    )

    # Step 9: Train
    print(f"\nStarting KTO training...")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Gradient accumulation: {config.training.gradient_accumulation_steps}")
    print(f"  Effective batch: {config.training.batch_size * config.training.gradient_accumulation_steps}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Beta: {beta}")
    print(f"  Desirable/Undesirable weight: {desirable_weight}/{undesirable_weight}\n")

    trainer.train()

    # Step 10: Save the trained adapter
    save_path = Path(config.training.output_dir) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"\nModel saved to {save_path}")
    print("KTO training complete!")


if __name__ == "__main__":
    main()
