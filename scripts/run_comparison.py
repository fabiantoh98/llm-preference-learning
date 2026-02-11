"""Overnight runner for full preference learning comparison.

Runs all training methods sequentially on the full dataset, then
evaluates all models using the reward model as judge. Epoch counts
and batch sizes are read from each method's config_full.yaml.

Run order:
    1. Reward model (needed for evaluation)
    2. DPO (chat model)
    3. ORPO (chat model)
    4. ORPO (base model)
    5. KTO (chat model)
    6. Evaluation (all models scored by reward model)

Note: PPO Option A (100 episodes, from learning run) is included in
evaluation automatically if present at ./outputs/rlhf/ppo/final.

Usage:
    cd llm-preference-learning
    uv run python scripts/run_comparison.py
"""

import gc
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).parent.parent


def get_step_name(step: dict) -> str:
    """Build a descriptive step name by reading its config.

    Args:
        step: Step dict with label, script, and optional config path.

    Returns:
        Formatted name string including epochs/episodes from config.
    """
    label = step["label"]
    config_rel = step.get("config")
    if not config_rel:
        return label

    config_path = PROJECT_ROOT / config_rel
    if not config_path.exists():
        return label

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    training = raw.get("training", {})
    epochs = training.get("num_epochs")
    ppo = raw.get("ppo", {})
    episodes = ppo.get("num_steps")

    if "PPO" in label and episodes:
        return f"{label}, {episodes} episodes"
    if epochs:
        return f"{label}, {epochs} epochs"
    return label


STEPS = [
    {
        "label": "Reward Model (full)",
        "script": "experiments/04_rlhf/train_reward_model.py",
        "config": "experiments/04_rlhf/config_full.yaml",
    },
    {
        "label": "DPO (chat, full)",
        "script": "experiments/01_dpo/train_dpo.py",
        "config": "experiments/01_dpo/config_full.yaml",
    },
    {
        "label": "ORPO (chat, full)",
        "script": "experiments/02_orpo/train_orpo.py",
        "config": "experiments/02_orpo/config_full_chat.yaml",
    },
    {
        "label": "ORPO (base, full)",
        "script": "experiments/02_orpo/train_orpo.py",
        "config": "experiments/02_orpo/config_full_base.yaml",
    },
    {
        "label": "KTO (chat, full)",
        "script": "experiments/03_kto/train_kto.py",
        "config": "experiments/03_kto/config_full.yaml",
    },
    {
        "label": "Evaluation (reward model as judge)",
        "script": "scripts/evaluate_models.py",
        "config": None,
    },
]


def get_gpu_mem_mb() -> float | None:
    """Get current GPU memory usage from nvidia-smi in MB."""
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


def cleanup_gpu_between_steps(timeout: int = 30) -> None:
    """Force GPU memory cleanup between training steps.

    Resets the CUDA context, runs garbage collection, and waits
    until nvidia-smi confirms memory has been released.

    Args:
        timeout: Max seconds to wait for memory to drop.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    baseline = get_gpu_mem_mb()
    if baseline is None:
        time.sleep(5)
        return

    # Wait for VRAM to settle below 500 MB (idle GPU + driver overhead)
    for i in range(timeout):
        mem = get_gpu_mem_mb()
        if mem is not None and mem < 500:
            print(f"  GPU cleared: {mem:.0f} MB (waited {i}s)")
            return
        time.sleep(1)

    final = get_gpu_mem_mb()
    print(f"  WARNING: GPU memory still at {final:.0f} MB after {timeout}s wait")


def format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted string like '1h 23m 45s'.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def run_step(step: dict, step_name: str, step_num: int, total: int) -> tuple[bool, float]:
    """Run a single training step.

    Args:
        step: Step configuration dict with label, script, config.
        step_name: Display name for this step (with epochs/episodes).
        step_num: Current step number (1-indexed).
        total: Total number of steps.

    Returns:
        Tuple of (success bool, duration in seconds).
    """
    print(f"\n{'#' * 70}")
    print(f"  STEP {step_num}/{total}: {step_name}")
    print(f"{'#' * 70}\n")

    script_path = PROJECT_ROOT / step["script"]
    cmd = [sys.executable, str(script_path)]
    if step["config"]:
        config_path = PROJECT_ROOT / step["config"]
        cmd.append(str(config_path))

    start = time.time()
    try:
        subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            check=True,
        )
        duration = time.time() - start
        print(f"\n  [OK] {step_name} completed in {format_duration(duration)}")
        return True, duration
    except subprocess.CalledProcessError as e:
        duration = time.time() - start
        print(f"\n  [FAIL] {step_name} failed after {format_duration(duration)}")
        print(f"  Return code: {e.returncode}")
        return False, duration


def main() -> None:
    """Run the full comparison pipeline."""
    step_names = [get_step_name(step) for step in STEPS]

    print("=" * 70)
    print("  PREFERENCE LEARNING FULL COMPARISON - OVERNIGHT RUN")
    print("=" * 70)
    print(f"\n  Dataset: Intel/orca_dpo_pairs (12,859 samples)")
    print(f"  Steps: {len(STEPS)}")
    print(f"\n  Methods:")
    for i, name in enumerate(step_names, 1):
        print(f"    {i}. {name}")

    total_start = time.time()
    results = []

    for i, (step, name) in enumerate(zip(STEPS, step_names), 1):
        success, duration = run_step(step, name, i, len(STEPS))
        results.append({
            "name": name,
            "success": success,
            "duration": duration,
        })

        if not success:
            print(f"\n  Step {i} failed. Continuing with remaining steps...")

        if i < len(STEPS):
            print(f"\n  Cleaning up GPU before next step...")
            cleanup_gpu_between_steps()

    # Summary
    total_duration = time.time() - total_start
    print(f"\n\n{'=' * 70}")
    print(f"  COMPARISON RUN COMPLETE")
    print(f"{'=' * 70}")
    print(f"\n  Total time: {format_duration(total_duration)}")
    print(f"\n  {'Step':<45} {'Status':>8} {'Duration':>12}")
    print(f"  {'-' * 65}")
    for r in results:
        status = "OK" if r["success"] else "FAIL"
        print(f"  {r['name']:<45} {status:>8} {format_duration(r['duration']):>12}")

    failed = [r for r in results if not r["success"]]
    if failed:
        print(f"\n  {len(failed)} step(s) failed:")
        for r in failed:
            print(f"    - {r['name']}")
    else:
        print(f"\n  All steps completed successfully!")

    print(f"\n  Results saved to: ./outputs/comparison/")
    print(f"  Evaluation results: ./outputs/comparison/evaluation_results.json")


if __name__ == "__main__":
    main()
