"""Reward Model training for RLHF pipeline (Stage 1).

Trains a reward model that scores responses on a preference scale.
Given (prompt, response), it outputs a scalar reward score.
Trained on preference pairs: chosen responses should score higher
than rejected responses.

Usage:
    cd llm-preference-learning
    uv run python experiments/04_rlhf/train_reward_model.py
"""

import sys
from pathlib import Path

import torch
import yaml
from trl import RewardConfig, RewardTrainer

from preference_learning.config import load_config
from preference_learning.dataloaders.loaders import load_preference_dataset
from preference_learning.utils.helpers import (

    get_device_info,
    load_tokenizer,
    setup_wandb,
)

# Reward model uses AutoModelForSequenceClassification, not CausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

EXPERIMENT_DIR = Path(__file__).parent
CONFIG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else EXPERIMENT_DIR / "config.yaml"


def load_reward_model(config, num_labels: int = 1):
    """Load a sequence classification model with LoRA for reward modeling.

    Unlike the causal LM used for generation, the reward model uses
    AutoModelForSequenceClassification which adds a classification head
    on top of the transformer that outputs a single scalar score.

    Args:
        config: Experiment configuration.
        num_labels: Number of output labels (1 for scalar reward).

    Returns:
        Model with classification head and LoRA adapters.
    """
    model_path = config.get_model_path()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        num_labels=num_labels,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=config.lora.target_modules,
        bias="none",
        task_type="SEQ_CLS",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Reward model loaded: {total:,} total params, {trainable:,} trainable "
          f"({100 * trainable / total:.2f}%)")

    return model


def main() -> None:
    """Run reward model training."""
    # Step 1: Check device
    device_info = get_device_info()
    print(f"Device: {device_info['device_name']}")
    if device_info["cuda_available"]:
        print(f"VRAM: {device_info['vram_gb']} GB")

    # Step 2: Load config
    config = load_config(CONFIG_PATH)
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    rm_config = raw_config.get("reward_model", {})

    print(f"\nMode: {config.mode}")
    print(f"Model: {config.get_model_path()}")
    print(f"Dataset: {config.get_dataset_path()}")

    # Step 3: Setup W&B
    config.wandb.run_name = "rlhf-reward-model-tinyllama"
    setup_wandb(config, method_name="rlhf-reward")

    # Step 4: Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(config)

    # Step 5: Load reward model (classification head, not causal LM)
    print("Loading reward model with LoRA...")
    model = load_reward_model(config)

    # Step 6: Load dataset
    print("\nLoading dataset...")
    dataset, dataset_info = load_preference_dataset(config)
    print(f"Loaded {dataset_info.num_samples} samples from {dataset_info.source}")

    # Split into train/eval for reward model accuracy tracking
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    print(f"Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

    # Step 7: Configure reward trainer
    output_dir = rm_config.get("output_dir", "./outputs/rlhf/reward_model")
    reward_config = RewardConfig(
        output_dir=output_dir,
        num_train_epochs=rm_config.get("num_epochs", 1),
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=rm_config.get("learning_rate", 5e-5),
        max_length=config.training.max_length,
        warmup_ratio=config.training.warmup_ratio,
        bf16=config.training.bf16,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="wandb" if config.wandb.enabled else "none",
    )

    # Step 8: Create reward trainer
    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # Step 9: Train
    print(f"\nStarting Reward Model training...")
    print(f"  This model learns to score responses (higher = better)")
    print(f"  Epochs: {rm_config.get('num_epochs', 1)}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples: {len(eval_dataset)}\n")

    trainer.train()

    # Step 10: Save
    save_path = Path(output_dir) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"\nReward model saved to {save_path}")
    print("Reward model training complete!")
    print("\nNext step: run train_ppo.py to optimize the policy with this reward model")


if __name__ == "__main__":
    main()
