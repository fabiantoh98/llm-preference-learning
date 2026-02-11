"""Pre-flight sanity check for the full comparison run.

Runs a few test training steps for each method to measure:
- Peak VRAM usage (detects shared memory spillover risk)
- Time per training step (estimates total training time)
- Whether the setup loads and trains without errors

Run this before the overnight comparison to catch issues early.

Usage:
    cd llm-preference-learning
    uv run python scripts/sanity_check.py
    uv run python scripts/sanity_check.py --steps 3
"""

import argparse
import gc
import math
import subprocess
import threading
import time
from pathlib import Path

import torch
import yaml
from transformers import TrainerCallback

from preference_learning.config import load_config
from preference_learning.dataloaders.loaders import load_preference_dataset
from preference_learning.utils.helpers import (
    get_device_info,
    load_model_with_lora,
    load_tokenizer,
)

PROJECT_ROOT = Path(__file__).parent.parent

METHODS = [
    {
        "name": "Reward Model",
        "config": "experiments/04_rlhf/config_full.yaml",
        "key": "reward",
    },
    {
        "name": "DPO (chat)",
        "config": "experiments/01_dpo/config_full.yaml",
        "key": "dpo",
    },
    {
        "name": "ORPO (chat)",
        "config": "experiments/02_orpo/config_full_chat.yaml",
        "key": "orpo_chat",
    },
    {
        "name": "ORPO (base)",
        "config": "experiments/02_orpo/config_full_base.yaml",
        "key": "orpo_base",
    },
    {
        "name": "KTO (chat)",
        "config": "experiments/03_kto/config_full.yaml",
        "key": "kto",
    },
]


class StepTimerCallback(TrainerCallback):
    """Records wall-clock time for each training step."""

    def __init__(self):
        self.step_times: list[float] = []
        self._step_start: float | None = None

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self._step_start is not None:
            self.step_times.append(time.time() - self._step_start)


class VramMonitor:
    """Background thread polling nvidia-smi for peak VRAM during a test."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak_mb: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.peak_mb = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        return self.peak_mb

    def _poll(self) -> None:
        while self._running:
            mem = get_nvidia_smi_mem_mb()
            if mem is not None and mem > self.peak_mb:
                self.peak_mb = mem
            time.sleep(self.interval)


def get_nvidia_smi_mem_mb() -> float | None:
    """Get current dedicated GPU memory usage from nvidia-smi in MB."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return float(result.stdout.strip())
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    return None


def cleanup_gpu() -> None:
    """Aggressively free GPU memory between tests."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
    time.sleep(2)


def format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration string.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted string like '1h 23m' or '45m'.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def compute_total_steps(config_path: Path, num_train_samples: int) -> int:
    """Compute total training steps from config and sample count.

    Args:
        config_path: Path to the YAML config file.
        num_train_samples: Number of training samples.

    Returns:
        Total number of optimizer steps for the full training run.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    training = raw.get("training", {})
    batch_size = training.get("batch_size", 2)
    grad_accum = training.get("gradient_accumulation_steps", 4)
    num_epochs = training.get("num_epochs", 2)

    steps_per_epoch = math.ceil(num_train_samples / (batch_size * grad_accum))
    return steps_per_epoch * num_epochs


def compute_ppo_total_steps(config_path: Path) -> int:
    """Compute total PPO training steps from config.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Total number of PPO steps.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    ppo = raw.get("ppo", {})
    total_episodes = ppo.get("num_steps", 500)
    mini_batch = ppo.get("mini_batch_size", 2)
    return math.ceil(total_episodes / mini_batch)


# ---------------------------------------------------------------------------
# Test functions for each method
# ---------------------------------------------------------------------------

def test_reward_model(config_path: Path, test_steps: int) -> dict:
    """Test reward model training.

    Args:
        config_path: Path to config YAML.
        test_steps: Number of training steps to run.

    Returns:
        Dict with avg_step_time, total_steps, num_train_samples.
    """
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    from trl import RewardConfig, RewardTrainer

    config = load_config(config_path)
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    rm_config = raw.get("reward_model", {})

    tokenizer = load_tokenizer(config)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        config.get_model_path(), quantization_config=bnb_config,
        num_labels=1, device_map="auto", torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = PeftLoraConfig(
        r=config.lora.r, lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=config.lora.target_modules, bias="none", task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora_config)

    dataset, _ = load_preference_dataset(config)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    num_train_samples = len(train_dataset)

    timer = StepTimerCallback()
    reward_cfg = RewardConfig(
        output_dir="./outputs/_sanity_check",
        num_train_epochs=100, max_steps=test_steps,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=rm_config.get("learning_rate", 5e-5),
        max_length=config.training.max_length,
        bf16=config.training.bf16, logging_steps=1,
        save_strategy="no", report_to="none",
        remove_unused_columns=False,
    )
    trainer = RewardTrainer(
        model=model, args=reward_cfg,
        train_dataset=train_dataset, eval_dataset=split["test"],
        processing_class=tokenizer, callbacks=[timer],
    )
    trainer.train()

    total_steps = compute_total_steps(config_path, num_train_samples)
    step_times = timer.step_times[1:] if len(timer.step_times) > 1 else timer.step_times
    avg_step = sum(step_times) / len(step_times) if step_times else 0

    del trainer, model, tokenizer, dataset, train_dataset, split
    cleanup_gpu()

    return {
        "avg_step_time": avg_step,
        "total_steps": total_steps,
        "num_train_samples": num_train_samples,
    }


def test_dpo(config_path: Path, test_steps: int) -> dict:
    """Test DPO training.

    Args:
        config_path: Path to config YAML.
        test_steps: Number of training steps to run.

    Returns:
        Dict with avg_step_time, total_steps, num_train_samples.
    """
    from trl import DPOConfig, DPOTrainer

    config = load_config(config_path)
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    beta = raw.get("beta", 0.1)

    tokenizer = load_tokenizer(config)
    model = load_model_with_lora(config)
    dataset, _ = load_preference_dataset(config)
    num_train_samples = len(dataset)

    timer = StepTimerCallback()
    dpo_cfg = DPOConfig(
        output_dir="./outputs/_sanity_check",
        num_train_epochs=100, max_steps=test_steps,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_length,
        max_prompt_length=config.training.max_prompt_length,
        beta=beta, bf16=config.training.bf16,
        logging_steps=1, save_strategy="no", report_to="none",
        remove_unused_columns=False,
    )
    trainer = DPOTrainer(
        model=model, args=dpo_cfg, train_dataset=dataset,
        processing_class=tokenizer, callbacks=[timer],
    )
    trainer.train()

    total_steps = compute_total_steps(config_path, num_train_samples)
    step_times = timer.step_times[1:] if len(timer.step_times) > 1 else timer.step_times
    avg_step = sum(step_times) / len(step_times) if step_times else 0

    del trainer, model, tokenizer, dataset
    cleanup_gpu()

    return {
        "avg_step_time": avg_step,
        "total_steps": total_steps,
        "num_train_samples": num_train_samples,
    }


def test_orpo(config_path: Path, test_steps: int) -> dict:
    """Test ORPO training (works for both chat and base model configs).

    Args:
        config_path: Path to config YAML.
        test_steps: Number of training steps to run.

    Returns:
        Dict with avg_step_time, total_steps, num_train_samples.
    """
    from trl.experimental.orpo import ORPOConfig, ORPOTrainer

    config = load_config(config_path)
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    lambda_orpo = raw.get("lambda_orpo", 0.1)

    tokenizer = load_tokenizer(config)
    model = load_model_with_lora(config)
    dataset, _ = load_preference_dataset(config)

    def normalize_for_orpo(example):
        example["prompt"] = example["prompt"].strip() + "\n"
        example["chosen"] = example["chosen"].strip()
        example["rejected"] = example["rejected"].strip()
        return example

    dataset = dataset.map(normalize_for_orpo)
    num_train_samples = len(dataset)

    timer = StepTimerCallback()
    orpo_cfg = ORPOConfig(
        output_dir="./outputs/_sanity_check",
        num_train_epochs=100, max_steps=test_steps,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_length,
        max_prompt_length=config.training.max_prompt_length,
        beta=lambda_orpo, bf16=config.training.bf16,
        logging_steps=1, save_strategy="no", report_to="none",
        remove_unused_columns=False,
    )
    trainer = ORPOTrainer(
        model=model, args=orpo_cfg, train_dataset=dataset,
        processing_class=tokenizer, callbacks=[timer],
    )
    trainer.train()

    total_steps = compute_total_steps(config_path, num_train_samples)
    step_times = timer.step_times[1:] if len(timer.step_times) > 1 else timer.step_times
    avg_step = sum(step_times) / len(step_times) if step_times else 0

    del trainer, model, tokenizer, dataset
    cleanup_gpu()

    return {
        "avg_step_time": avg_step,
        "total_steps": total_steps,
        "num_train_samples": num_train_samples,
    }


def test_kto(config_path: Path, test_steps: int) -> dict:
    """Test KTO training.

    Args:
        config_path: Path to config YAML.
        test_steps: Number of training steps to run.

    Returns:
        Dict with avg_step_time, total_steps, num_train_samples.
    """
    from datasets import Dataset
    from trl import KTOConfig, KTOTrainer

    config = load_config(config_path)
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    beta = raw.get("beta", 0.1)
    desirable_weight = raw.get("desirable_weight", 1.0)
    undesirable_weight = raw.get("undesirable_weight", 1.0)

    tokenizer = load_tokenizer(config)
    model = load_model_with_lora(config)
    dataset, _ = load_preference_dataset(config)

    # Convert pairwise to binary format
    prompts, completions, labels = [], [], []
    for row in dataset:
        prompts.append(row["prompt"])
        completions.append(row["chosen"])
        labels.append(True)
        prompts.append(row["prompt"])
        completions.append(row["rejected"])
        labels.append(False)
    kto_dataset = Dataset.from_dict(
        {"prompt": prompts, "completion": completions, "label": labels}
    )
    num_train_samples = len(kto_dataset)

    timer = StepTimerCallback()
    kto_cfg = KTOConfig(
        output_dir="./outputs/_sanity_check",
        num_train_epochs=100, max_steps=test_steps,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_length,
        beta=beta, desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
        bf16=config.training.bf16,
        logging_steps=1, save_strategy="no", report_to="none",
        remove_unused_columns=False,
    )
    trainer = KTOTrainer(
        model=model, args=kto_cfg, train_dataset=kto_dataset,
        processing_class=tokenizer, callbacks=[timer],
    )
    trainer.train()

    total_steps = compute_total_steps(config_path, num_train_samples)
    step_times = timer.step_times[1:] if len(timer.step_times) > 1 else timer.step_times
    avg_step = sum(step_times) / len(step_times) if step_times else 0

    del trainer, model, tokenizer, dataset, kto_dataset
    cleanup_gpu()

    return {
        "avg_step_time": avg_step,
        "total_steps": total_steps,
        "num_train_samples": num_train_samples,
    }


def test_ppo_4bit(config_path: Path, test_steps: int) -> dict:
    """Test PPO 4-bit training (loads all 4 models to measure peak VRAM).

    Args:
        config_path: Path to config YAML.
        test_steps: Number of PPO episodes to test.

    Returns:
        Dict with avg_step_time, total_steps, num_train_samples.
    """
    from datasets import load_from_disk
    from peft import LoraConfig as PeftLoraConfig
    from peft import prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        BitsAndBytesConfig,
    )
    from trl import PPOConfig, PPOTrainer

    config = load_config(config_path)
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    ppo_params = raw.get("ppo", {})

    # Find a reward model (comparison or learning run)
    rm_path = Path(raw["reward_model"]["output_dir"]) / "final"
    if not rm_path.exists():
        rm_path = Path("./outputs/rlhf/reward_model/final")
    if not rm_path.exists():
        return {"error": "No reward model found. Train one first."}

    tokenizer = load_tokenizer(config)
    tokenizer.padding_side = "left"

    dataset = load_from_disk(config.get_dataset_path())
    if config.dataset.max_samples:
        dataset = dataset.select(range(min(config.dataset.max_samples, len(dataset))))
    dataset = dataset.rename_column("question", "prompt")
    dataset = dataset.select_columns(["prompt"])

    def tokenize_prompt(example):
        tokens = tokenizer(
            example["prompt"], truncation=True,
            max_length=config.training.max_prompt_length,
        )
        example["input_ids"] = tokens["input_ids"]
        return example

    dataset = dataset.map(tokenize_prompt)
    dataset = dataset.remove_columns(["prompt"])
    split = dataset.train_test_split(test_size=0.1, seed=42)

    model_path = config.get_model_path()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )

    # use_gradient_checkpointing=False: cast layer norms to float32 (needed)
    # but skip gradient checkpointing (conflicts with PPOTrainer's wrapper)
    policy_model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )
    policy_model = prepare_model_for_kbit_training(
        policy_model, use_gradient_checkpointing=False
    )

    ref_model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )

    value_model = AutoModelForSequenceClassification.from_pretrained(
        model_path, quantization_config=bnb_config,
        num_labels=1, device_map="auto", torch_dtype=torch.bfloat16,
    )
    value_model = prepare_model_for_kbit_training(
        value_model, use_gradient_checkpointing=False
    )

    reward_model = AutoModelForSequenceClassification.from_pretrained(
        str(rm_path), num_labels=1,
        device_map="auto", torch_dtype=torch.bfloat16,
    )

    peft_config = PeftLoraConfig(
        r=config.lora.r, lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=config.lora.target_modules, bias="none",
        task_type="CAUSAL_LM",
    )

    test_episodes = ppo_params.get("mini_batch_size", 2) * test_steps
    ppo_config = PPOConfig(
        output_dir="./outputs/_sanity_check",
        learning_rate=ppo_params.get("learning_rate", 1.41e-5),
        num_ppo_epochs=ppo_params.get("ppo_epochs", 2),
        per_device_train_batch_size=ppo_params.get("mini_batch_size", 2),
        num_mini_batches=1,
        total_episodes=test_episodes,
        response_length=ppo_params.get("max_new_tokens", 128),
        temperature=0.7, kl_coef=0.05,
        num_sample_generations=0, bf16=config.training.bf16,
        logging_steps=1, save_strategy="no", report_to="none",
    )

    timer = StepTimerCallback()
    trainer = PPOTrainer(
        args=ppo_config, processing_class=tokenizer,
        model=policy_model, ref_model=ref_model,
        reward_model=reward_model, value_model=value_model,
        train_dataset=split["train"], eval_dataset=split["test"],
        peft_config=peft_config, callbacks=[timer],
    )

    train_start = time.time()
    trainer.train()
    train_duration = time.time() - train_start

    total_steps = compute_ppo_total_steps(config_path)

    # PPO timer may not fire per-step like HF Trainer, fall back to wall clock
    if timer.step_times:
        step_times = timer.step_times[1:] if len(timer.step_times) > 1 else timer.step_times
        avg_step = sum(step_times) / len(step_times)
    else:
        avg_step = train_duration / max(test_steps, 1)

    del trainer, policy_model, ref_model, value_model, reward_model
    del tokenizer, dataset, split
    cleanup_gpu()

    return {
        "avg_step_time": avg_step,
        "total_steps": total_steps,
        "num_train_samples": test_episodes,
    }


# ---------------------------------------------------------------------------
# Test dispatcher
# ---------------------------------------------------------------------------

TEST_FUNCTIONS = {
    "reward": test_reward_model,
    "dpo": test_dpo,
    "orpo_chat": test_orpo,
    "orpo_base": test_orpo,
    "kto": test_kto,
    "ppo_4bit": test_ppo_4bit,
}


def run_single_test(
    method: dict, test_steps: int, vram_total_mb: float,
) -> dict:
    """Run a single method's sanity check with VRAM monitoring.

    Args:
        method: Method config dict with name, config, key.
        test_steps: Number of training steps to test.
        vram_total_mb: Total dedicated VRAM in MB.

    Returns:
        Result dict with all metrics.
    """
    name = method["name"]
    config_path = PROJECT_ROOT / method["config"]
    test_fn = TEST_FUNCTIONS[method["key"]]

    cleanup_gpu()
    baseline_mb = get_nvidia_smi_mem_mb() or 0

    monitor = VramMonitor(interval=0.3)
    monitor.start()

    print(f"\n  Testing {name}...")
    print(f"    Config: {method['config']}")
    print(f"    Baseline VRAM: {baseline_mb / 1024:.2f} GB")

    try:
        result = test_fn(config_path, test_steps)
    except torch.cuda.OutOfMemoryError:
        monitor.stop()
        cleanup_gpu()
        return {
            "name": name,
            "error": "CUDA OOM",
            "peak_vram_gb": vram_total_mb / 1024,
            "spillover": True,
        }
    except Exception as e:
        monitor.stop()
        cleanup_gpu()
        return {"name": name, "error": str(e)}

    peak_nvidia_mb = monitor.stop()

    if "error" in result:
        return {"name": name, "error": result["error"]}

    peak_gb = peak_nvidia_mb / 1024
    spillover = peak_nvidia_mb > (vram_total_mb * 0.95)
    est_time_s = result["total_steps"] * result["avg_step_time"]

    print(f"    Peak VRAM: {peak_gb:.2f} GB / {vram_total_mb / 1024:.1f} GB")
    print(f"    Avg step time: {result['avg_step_time']:.2f}s")
    print(f"    Total steps (full run): {result['total_steps']}")
    print(f"    Estimated time: {format_duration(est_time_s)}")
    if spillover:
        print(f"    >> SHARED MEMORY SPILLOVER DETECTED")

    return {
        "name": name,
        "peak_vram_gb": peak_gb,
        "avg_step_time": result["avg_step_time"],
        "total_steps": result["total_steps"],
        "est_time_s": est_time_s,
        "spillover": spillover,
        "error": None,
    }


def main() -> None:
    """Run sanity checks for all training methods."""
    parser = argparse.ArgumentParser(description="Pre-flight sanity check")
    parser.add_argument(
        "--steps", type=int, default=5,
        help="Number of test training steps per method (default: 5)",
    )
    args = parser.parse_args()

    device_info = get_device_info()
    if not device_info["cuda_available"]:
        print("ERROR: CUDA not available.")
        return

    smi_mem = get_nvidia_smi_mem_mb()
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        vram_total_mb = float(result.stdout.strip())
    except Exception:
        vram_total_mb = float(device_info.get("vram_gb", "8")) * 1024

    print("=" * 70)
    print("  SANITY CHECK - PRE-FLIGHT FOR OVERNIGHT COMPARISON")
    print("=" * 70)
    print(f"  GPU: {device_info['device_name']}")
    print(f"  VRAM: {vram_total_mb / 1024:.1f} GB")
    print(f"  Test steps per method: {args.steps}")
    print(f"  Methods to test: {len(METHODS)}")

    results = []
    for method in METHODS:
        result = run_single_test(method, args.steps, vram_total_mb)
        results.append(result)

    # Summary table
    print(f"\n\n{'=' * 70}")
    print("  SANITY CHECK RESULTS")
    print(f"{'=' * 70}")
    print(
        f"  {'Method':<25} {'Peak VRAM':>10} {'Step Time':>10} "
        f"{'Steps':>8} {'Est. Time':>10} {'Status':>8}"
    )
    print(f"  {'-' * 68}")

    total_est_time = 0
    any_spillover = False
    any_error = False

    for r in results:
        if r.get("error"):
            print(f"  {r['name']:<25} {'---':>10} {'---':>10} {'---':>8} {'---':>10} {'FAIL':>8}")
            print(f"    Error: {r['error']}")
            any_error = True
            continue

        status = "SPILL" if r["spillover"] else "OK"
        if r["spillover"]:
            any_spillover = True

        total_est_time += r["est_time_s"]
        print(
            f"  {r['name']:<25} {r['peak_vram_gb']:>8.2f}GB "
            f"{r['avg_step_time']:>9.2f}s {r['total_steps']:>8} "
            f"{format_duration(r['est_time_s']):>10} {status:>8}"
        )

    print(f"  {'-' * 68}")
    print(f"  {'TOTAL':<25} {'':>10} {'':>10} {'':>8} {format_duration(total_est_time):>10}")
    print(f"\n  VRAM budget: {vram_total_mb / 1024:.1f} GB")

    if any_spillover:
        print("  WARNING: Some methods exceed dedicated VRAM!")
        print("  >> Reduce batch_size for those methods to avoid shared memory slowdown.")
    elif any_error:
        print("  WARNING: Some methods failed. Fix errors before overnight run.")
    else:
        print("  All methods fit within dedicated VRAM. Ready for overnight run!")

    print(f"\n  To start: uv run python scripts/run_comparison.py")


if __name__ == "__main__":
    main()
