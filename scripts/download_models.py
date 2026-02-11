"""Download models from HuggingFace for offline use.

Run this once with stable internet. Models are saved to ./models/
and can be loaded offline afterwards.

Usage:
    python scripts/download_models.py                 # download TinyLlama (default)
    python scripts/download_models.py --all           # download all models
"""

import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "save_path": "./models/tinyllama",
        "description": "1.1B chat model - already instruction-tuned",
    },
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T": {
        "save_path": "./models/tinyllama-base",
        "description": "1.1B base model - no instruction tuning, ideal for ORPO",
    },
    "microsoft/phi-2": {
        "save_path": "./models/phi2",
        "description": "2.7B params - higher quality, needs more VRAM",
    },
}


def download_model(model_name: str, save_path: str) -> None:
    """Download model and tokenizer from HuggingFace and save locally.

    Args:
        model_name: HuggingFace model identifier.
        save_path: Local directory to save the model.
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(str(save_path))

    print(f"Downloading model {model_name} (this may take a while)...")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.save_pretrained(str(save_path))

    print(f"Saved to {save_path}")


def main() -> None:
    """Parse arguments and download requested models."""
    parser = argparse.ArgumentParser(description="Download models for offline use")
    parser.add_argument(
        "--all", action="store_true", help="Download all models"
    )
    parser.add_argument(
        "--model", type=str, choices=list(MODELS.keys()),
        help="Download a specific model"
    )
    args = parser.parse_args()

    if args.all:
        targets = MODELS
    elif args.model:
        targets = {args.model: MODELS[args.model]}
    else:
        default = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        targets = {default: MODELS[default]}
        print(f"No model specified, downloading default: {default}")
        print("Use --all for all models, or --model <name> for a specific one.\n")

    for name, meta in targets.items():
        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"Description: {meta['description']}")
        print(f"Save path: {meta['save_path']}")
        print(f"{'='*60}")

        download_model(name, meta["save_path"])

    print("\nAll downloads complete. You can now train offline with mode: 'offline'")


if __name__ == "__main__":
    main()
