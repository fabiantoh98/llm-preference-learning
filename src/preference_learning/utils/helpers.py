"""Common utilities for model loading, LoRA setup, and W&B initialization.

Shared across all experiment types (DPO, ORPO, KTO, RLHF).
"""

import os

import torch
import wandb
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from preference_learning.config import ExperimentConfig


def load_tokenizer(config: ExperimentConfig) -> AutoTokenizer:
    """Load and configure the tokenizer.

    Sets padding token to EOS token if not already set, which is
    required for batch training with causal language models.

    Args:
        config: Experiment configuration with model path settings.

    Returns:
        Configured AutoTokenizer ready for training.
    """
    model_path = config.get_model_path()
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_model_with_lora(config: ExperimentConfig) -> AutoModelForCausalLM:
    """Load a causal language model with 4-bit quantization and LoRA adapters.

    This is the standard setup for memory-efficient fine-tuning:
    1. Load base model in 4-bit precision (reduces memory ~4x)
    2. Prepare for quantized training (fixes batch norm layers)
    3. Attach LoRA adapters (only these get trained)

    Args:
        config: Experiment configuration with model and LoRA settings.

    Returns:
        Model with LoRA adapters attached, ready for training.
    """
    model_path = config.get_model_path()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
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
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Model loaded: {total:,} total params, {trainable:,} trainable "
          f"({100 * trainable / total:.2f}%)")

    return model


def setup_wandb(config: ExperimentConfig, method_name: str) -> None:
    """Initialize Weights & Biases tracking.

    Handles online/offline/disabled modes based on config.
    In offline mode, logs are stored locally and can be synced later
    with `wandb sync`.

    Args:
        config: Experiment configuration with W&B settings.
        method_name: Name of the training method (e.g., "dpo", "orpo").
    """
    if not config.wandb.enabled or config.wandb.mode == "disabled":
        os.environ["WANDB_DISABLED"] = "true"
        print("W&B tracking disabled")
        return

    os.environ["WANDB_MODE"] = config.wandb.mode

    run_name = config.wandb.run_name or f"{method_name}-{config.model.name.split('/')[-1]}"

    wandb.init(
        project=config.wandb.project,
        name=run_name,
        config=config.model_dump(),
    )

    print(f"W&B initialized: project={config.wandb.project}, mode={config.wandb.mode}")


def get_device_info() -> dict[str, str | bool]:
    """Get information about available compute devices.

    Returns:
        Dictionary with device availability and names.
    """
    info = {
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
        "device_name": "CPU",
    }

    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["device_name"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}"

    return info
