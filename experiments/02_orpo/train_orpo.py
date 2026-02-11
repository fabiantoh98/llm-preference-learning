"""ORPO (Odds Ratio Preference Optimization) training script.

ORPO combines SFT and preference optimization in a single training step.
Unlike DPO, it does not require a reference model, reducing memory usage
and training complexity.

Usage:
    cd llm-preference-learning
    uv run python experiments/02_orpo/train_orpo.py
"""

import sys
from pathlib import Path

import yaml
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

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


def normalize_for_orpo(example: dict) -> dict:
    """Normalize text fields to ensure consistent tokenization boundaries.

    ORPO tokenizes prompt+chosen and prompt+rejected separately, then
    expects the prompt portion to have identical token lengths. BPE tokenizers
    can merge the last prompt token with the first response token differently
    depending on the response content (e.g., "Output:[" vs "Output: Sure").

    Adding a trailing newline to the prompt guarantees a clean token boundary
    because BPE tokenizers always keep newline as a separate token.

    Args:
        example: A single dataset row with prompt, chosen, rejected fields.

    Returns:
        The same row with normalized prompt/chosen/rejected.
    """
    example["prompt"] = example["prompt"].strip() + "\n"
    example["chosen"] = example["chosen"].strip()
    example["rejected"] = example["rejected"].strip()
    return example


def main() -> None:
    """Run ORPO training pipeline."""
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

    # Step 3: Load ORPO-specific lambda from config
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    lambda_orpo = raw_config.get("lambda_orpo", 0.1)
    print(f"ORPO lambda: {lambda_orpo}")

    # Step 4: Setup W&B
    setup_wandb(config, method_name="orpo")

    # Step 5: Load tokenizer and model
    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(config)

    print("Loading model with LoRA...")
    model = load_model_with_lora(config)

    # Step 6: Load and prepare dataset
    print("\nLoading dataset...")
    dataset, dataset_info = load_preference_dataset(config)
    print(f"Loaded {dataset_info.num_samples} samples from {dataset_info.source}")
    print(f"Columns: {dataset_info.columns}")

    # Step 6b: Normalize whitespace to prevent tokenization boundary mismatches
    dataset = dataset.map(normalize_for_orpo)
    print("Normalized text fields for ORPO tokenization")

    # Step 7: Configure ORPO trainer
    orpo_config = ORPOConfig(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_epochs,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_length,
        max_prompt_length=config.training.max_prompt_length,
        beta=lambda_orpo,
        warmup_ratio=config.training.warmup_ratio,
        bf16=config.training.bf16,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="wandb" if config.wandb.enabled else "none",
    )

    # Step 8: Create ORPO trainer (no reference model needed!)
    trainer = ORPOTrainer(
        model=model,
        args=orpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # Step 9: Train
    print(f"\nStarting ORPO training...")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Gradient accumulation: {config.training.gradient_accumulation_steps}")
    print(f"  Effective batch: {config.training.batch_size * config.training.gradient_accumulation_steps}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Lambda (OR weight): {lambda_orpo}\n")

    trainer.train()

    # Step 10: Save the trained adapter
    save_path = Path(config.training.output_dir) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"\nModel saved to {save_path}")
    print("ORPO training complete!")


if __name__ == "__main__":
    main()
