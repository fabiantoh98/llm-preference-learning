"""GPU memory and utilization monitor for training runs.

Polls nvidia-smi at regular intervals and logs dedicated VRAM usage,
GPU utilization, temperature, and detects shared memory spillover.
Run this in a separate terminal alongside training.

Usage:
    uv run python scripts/monitor_gpu.py
    uv run python scripts/monitor_gpu.py --interval 5 --warn-threshold 7.0
    uv run python scripts/monitor_gpu.py --log gpu_log.csv
"""

import argparse
import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path


def query_nvidia_smi() -> dict | None:
    """Query nvidia-smi for GPU stats.

    Returns:
        Dict with GPU metrics, or None if nvidia-smi fails.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,memory.free,"
                "utilization.gpu,utilization.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None

        values = [v.strip() for v in result.stdout.strip().split(",")]
        return {
            "mem_used_mb": float(values[0]),
            "mem_total_mb": float(values[1]),
            "mem_free_mb": float(values[2]),
            "gpu_util_pct": float(values[3]),
            "mem_util_pct": float(values[4]),
            "temp_c": float(values[5]),
            "power_w": float(values[6]) if values[6] != "[N/A]" else 0.0,
        }
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, IndexError):
        return None


def query_torch_memory() -> dict | None:
    """Query PyTorch CUDA memory stats if available.

    Returns:
        Dict with torch memory stats, or None if torch/CUDA not available.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None

        return {
            "torch_allocated_mb": torch.cuda.memory_allocated(0) / 1e6,
            "torch_reserved_mb": torch.cuda.memory_reserved(0) / 1e6,
            "torch_max_allocated_mb": torch.cuda.max_memory_allocated(0) / 1e6,
            "torch_max_reserved_mb": torch.cuda.max_memory_reserved(0) / 1e6,
        }
    except (ImportError, RuntimeError):
        return None


def format_bar(used: float, total: float, width: int = 30) -> str:
    """Create a visual memory usage bar.

    Args:
        used: Amount used.
        total: Total capacity.
        width: Bar width in characters.

    Returns:
        Formatted bar string like '[=========>          ] 45%'.
    """
    ratio = min(used / total, 1.0) if total > 0 else 0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {ratio * 100:.0f}%"


def main() -> None:
    """Run the GPU monitoring loop."""
    parser = argparse.ArgumentParser(description="Monitor GPU memory and utilization")
    parser.add_argument(
        "--interval",
        type=float,
        default=3,
        help="Polling interval in seconds (default: 3)",
    )
    parser.add_argument(
        "--warn-threshold",
        type=float,
        default=7.5,
        help="VRAM usage (GB) to trigger warning (default: 7.5)",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Path to CSV log file (optional)",
    )
    args = parser.parse_args()

    warn_threshold_mb = args.warn_threshold * 1024
    peak_mem_mb = 0.0
    shared_mem_detected = False
    csv_writer = None
    csv_file = None

    if args.log:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(log_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "timestamp", "mem_used_mb", "mem_total_mb", "mem_free_mb",
            "gpu_util_pct", "mem_util_pct", "temp_c", "power_w",
            "peak_mem_mb", "shared_spillover",
        ])

    print("=" * 65)
    print("  GPU MEMORY MONITOR")
    print("=" * 65)

    initial = query_nvidia_smi()
    if initial is None:
        print("  ERROR: nvidia-smi not available. Is NVIDIA driver installed?")
        return

    vram_total_gb = initial["mem_total_mb"] / 1024
    print(f"  GPU VRAM: {vram_total_gb:.1f} GB")
    print(f"  Warning threshold: {args.warn_threshold:.1f} GB")
    print(f"  Polling interval: {args.interval}s")
    if args.log:
        print(f"  Logging to: {args.log}")
    print(f"  Press Ctrl+C to stop")
    print("=" * 65)
    print()

    try:
        while True:
            stats = query_nvidia_smi()
            if stats is None:
                print("  [!] nvidia-smi query failed, retrying...")
                time.sleep(args.interval)
                continue

            now = datetime.now().strftime("%H:%M:%S")
            mem_used_mb = stats["mem_used_mb"]
            mem_total_mb = stats["mem_total_mb"]
            mem_used_gb = mem_used_mb / 1024
            mem_total_gb = mem_total_mb / 1024

            if mem_used_mb > peak_mem_mb:
                peak_mem_mb = mem_used_mb

            is_spillover = mem_used_mb > (mem_total_mb * 0.95)
            if is_spillover and not shared_mem_detected:
                shared_mem_detected = True

            bar = format_bar(mem_used_mb, mem_total_mb)

            status = ""
            if is_spillover:
                status = " << SHARED MEM SPILLOVER"
            elif mem_used_mb > warn_threshold_mb:
                status = " << WARNING: HIGH VRAM"

            print(
                f"  {now}  "
                f"VRAM: {mem_used_gb:5.1f}/{mem_total_gb:.1f} GB {bar}  "
                f"GPU: {stats['gpu_util_pct']:3.0f}%  "
                f"Temp: {stats['temp_c']:.0f}C  "
                f"Peak: {peak_mem_mb / 1024:.1f} GB"
                f"{status}"
            )

            if csv_writer:
                csv_writer.writerow([
                    now, mem_used_mb, mem_total_mb, stats["mem_free_mb"],
                    stats["gpu_util_pct"], stats["mem_util_pct"],
                    stats["temp_c"], stats["power_w"],
                    peak_mem_mb, is_spillover,
                ])
                csv_file.flush()

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print(f"\n{'=' * 65}")
        print("  MONITOR SUMMARY")
        print(f"{'=' * 65}")
        print(f"  Peak VRAM usage: {peak_mem_mb / 1024:.2f} GB / {mem_total_gb:.1f} GB")
        print(f"  Shared memory spillover detected: {'YES' if shared_mem_detected else 'No'}")
        if shared_mem_detected:
            print(f"  >> Reduce batch_size or model count to stay within dedicated VRAM")
        if args.log:
            print(f"  Log saved to: {args.log}")
        print()
    finally:
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
