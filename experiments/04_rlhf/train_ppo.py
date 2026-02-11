"""PPO training for RLHF pipeline (Stage 2).

Uses the trained reward model to optimize the LLM policy via
Proximal Policy Optimization (PPO). This is the actual RL step
in RLHF.

The trainer internally handles the RL loop:
  1. Sample prompts from dataset
  2. Policy model generates responses
  3. Reward model scores them
  4. PPO updates the policy to get higher scores
  5. KL penalty prevents drift from reference model

Prerequisites:
    Run train_reward_model.py first to create the reward model.

Usage:
    cd llm-preference-learning
    uv run python experiments/04_rlhf/train_ppo.py
"""

import sys
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)
from trl import PPOConfig, PPOTrainer

from preference_learning.config import load_config
from preference_learning.utils.helpers import (
    get_device_info,
    load_tokenizer,
    setup_wandb,
)

EXPERIMENT_DIR = Path(__file__).parent
CONFIG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else EXPERIMENT_DIR / "config.yaml"


def main() -> None:
    """Run PPO training with reward model."""
    # Step 1: Check device
    device_info = get_device_info()
    print(f"Device: {device_info['device_name']}")
    if device_info["cuda_available"]:
        print(f"VRAM: {device_info['vram_gb']} GB")

    # Step 2: Load config
    config = load_config(CONFIG_PATH)
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    ppo_params = raw_config.get("ppo", {})

    print(f"\nMode: {config.mode}")
    print(f"Model: {config.get_model_path()}")

    # Step 3: Check reward model exists
    rm_path = Path(raw_config["reward_model"]["output_dir"]) / "final"
    if not rm_path.exists():
        print(f"Reward model not found at {rm_path}")
        print("Run train_reward_model.py first!")
        return
    print(f"Reward model: {rm_path}")

    # Step 4: Setup W&B
    config.wandb.run_name = "rlhf-ppo-tinyllama"
    setup_wandb(config, method_name="rlhf-ppo")

    # Step 5: Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(config)
    tokenizer.padding_side = "left"

    # Step 6: Prepare dataset (tokenized prompts)
    print("Loading prompts...")
    dataset_path = config.get_dataset_path()
    dataset = load_from_disk(dataset_path)

    if config.dataset.max_samples:
        dataset = dataset.select(range(min(config.dataset.max_samples, len(dataset))))

    dataset = dataset.rename_column("question", "prompt")
    dataset = dataset.select_columns(["prompt"])

    def tokenize_prompt(example: dict) -> dict:
        """Tokenize prompt text into input_ids for PPO."""
        tokens = tokenizer(
            example["prompt"],
            truncation=True,
            max_length=config.training.max_prompt_length,
        )
        example["input_ids"] = tokens["input_ids"]
        return example

    dataset = dataset.map(tokenize_prompt)
    dataset = dataset.remove_columns(["prompt"])

    # Split for train/eval (eval needed for sample generation)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    print(f"Train: {len(train_dataset)} prompts, Eval: {len(eval_dataset)} prompts")

    # Step 7: Load models
    # 4 models needed - use 4-bit quantization for frozen models to fit in 8GB VRAM
    #   Policy (trainable, bf16 + LoRA) ~2.2GB
    #   Reference (frozen, 4-bit)       ~0.6GB
    #   Reward (frozen, 4-bit)           ~0.6GB
    #   Value (trainable, bf16 + LoRA)   ~2.2GB
    #   Total: ~5.6GB (fits in 8GB)
    model_path = config.get_model_path()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("\nLoading policy model (bf16 + LoRA)...")
    policy_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    )

    print("Loading reference model (4-bit, frozen)...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    print("Loading value model (bf16 + LoRA)...")
    value_model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16,
    )

    # Reward model was saved with LoRA adapters - can't combine with 4-bit loading.
    # Load in bf16 instead; it's frozen (no gradients stored) so memory is manageable.
    print("Loading reward model (bf16, frozen)...")
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        str(rm_path),
        num_labels=1,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    # Step 8: LoRA config for policy and value models
    peft_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=config.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Step 9: Configure PPO
    output_dir = ppo_params.get("output_dir", "./outputs/rlhf/ppo")
    ppo_config = PPOConfig(
        output_dir=output_dir,
        learning_rate=ppo_params.get("learning_rate", 1.41e-5),
        num_ppo_epochs=ppo_params.get("ppo_epochs", 2),
        per_device_train_batch_size=ppo_params.get("mini_batch_size", 2),
        num_mini_batches=1,
        total_episodes=ppo_params.get("num_steps", 100),
        response_length=ppo_params.get("max_new_tokens", 128),
        temperature=0.7,
        kl_coef=0.05,
        num_sample_generations=0,
        bf16=config.training.bf16,
        logging_steps=10,
        save_strategy="no",
        report_to="wandb" if config.wandb.enabled else "none",
    )

    # Step 10: Create PPO trainer
    trainer = PPOTrainer(
        args=ppo_config,
        processing_class=tokenizer,
        model=policy_model,
        ref_model=ref_model,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    # Step 11: Train
    print(f"\nStarting PPO training...")
    print(f"  Total episodes: {ppo_config.total_episodes}")
    print(f"  PPO epochs per batch: {ppo_config.num_ppo_epochs}")
    print(f"  Response length: {ppo_config.response_length}")
    print(f"  KL coefficient: {ppo_config.kl_coef}")
    print(f"  Temperature: {ppo_config.temperature}\n")

    trainer.train()

    # Step 12: Save
    save_path = Path(output_dir) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"\nPolicy model saved to {save_path}")
    print("PPO training complete!")


if __name__ == "__main__":
    main()
