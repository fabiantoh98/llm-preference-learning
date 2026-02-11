"""Evaluate and compare all trained preference learning models.

Loads each trained model, generates responses to a set of test prompts,
and scores them using the reward model as judge. Outputs a comparison
table with average reward scores.

Usage:
    cd llm-preference-learning
    uv run python scripts/evaluate_models.py
"""

import json
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

PROJECT_ROOT = Path(__file__).parent.parent
NUM_EVAL_PROMPTS = 200
MAX_NEW_TOKENS = 128


MODELS_TO_EVALUATE = {
    "DPO (chat)": {
        "base_model": "./models/tinyllama",
        "adapter_path": "./outputs/comparison/dpo_chat/final",
    },
    "ORPO (chat)": {
        "base_model": "./models/tinyllama",
        "adapter_path": "./outputs/comparison/orpo_chat/final",
    },
    "ORPO (base)": {
        "base_model": "./models/tinyllama-base",
        "adapter_path": "./outputs/comparison/orpo_base/final",
    },
    "KTO (chat)": {
        "base_model": "./models/tinyllama",
        "adapter_path": "./outputs/comparison/kto_chat/final",
    },
    "PPO-A (chat, 100ep)": {
        "base_model": "./models/tinyllama",
        "adapter_path": "./outputs/rlhf/ppo/final",
    },
}

REWARD_MODEL_PATH = "./outputs/comparison/reward_model/final"


def load_eval_prompts(dataset_path: str, num_prompts: int) -> list[str]:
    """Load evaluation prompts from the dataset.

    Uses the last N samples as eval set (training used the first portion).

    Args:
        dataset_path: Path to the saved dataset.
        num_prompts: Number of prompts to evaluate.

    Returns:
        List of prompt strings.
    """
    dataset = load_from_disk(dataset_path)
    total = len(dataset)
    start_idx = max(0, total - num_prompts)
    eval_slice = dataset.select(range(start_idx, total))

    prompts = []
    chosen_responses = []
    rejected_responses = []
    for row in eval_slice:
        prompts.append(row["question"])
        chosen_responses.append(row["chosen"])
        rejected_responses.append(row["rejected"])

    return prompts, chosen_responses, rejected_responses


def load_reward_model(
    rm_path: str,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """Load the trained reward model for scoring.

    Args:
        rm_path: Path to the saved reward model.

    Returns:
        Tuple of (reward model, tokenizer).
    """
    print(f"Loading reward model from {rm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(rm_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        rm_path,
        num_labels=1,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return model, tokenizer


def score_responses(
    reward_model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    responses: list[str],
    batch_size: int = 8,
) -> list[float]:
    """Score prompt-response pairs with the reward model.

    Args:
        reward_model: Trained reward model.
        tokenizer: Tokenizer for the reward model.
        prompts: List of prompts.
        responses: List of responses to score.
        batch_size: Batch size for scoring.

    Returns:
        List of reward scores.
    """
    scores = []
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        batch_responses = responses[i : i + batch_size]

        texts = [f"{p}\n{r}" for p, r in zip(batch_prompts, batch_responses)]
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(reward_model.device)

        with torch.no_grad():
            outputs = reward_model(**inputs)
            batch_scores = outputs.logits.squeeze(-1).cpu().tolist()

        if isinstance(batch_scores, float):
            batch_scores = [batch_scores]
        scores.extend(batch_scores)

    return scores


def generate_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = 4,
) -> list[str]:
    """Generate responses from a model for a list of prompts.

    Args:
        model: The language model.
        tokenizer: Tokenizer for the model.
        prompts: List of prompts.
        max_new_tokens: Maximum tokens to generate per response.
        batch_size: Batch size for generation.

    Returns:
        List of generated response strings.
    """
    model.eval()
    responses = []
    tokenizer.padding_side = "left"

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        inputs = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, output in enumerate(outputs):
            prompt_len = inputs["input_ids"][j].shape[0]
            response_tokens = output[prompt_len:]
            response_text = tokenizer.decode(response_tokens, skip_special_tokens=True)
            responses.append(response_text.strip())

    return responses


def load_trained_model(
    base_model_path: str,
    adapter_path: str,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a base model with its trained LoRA adapter.

    Args:
        base_model_path: Path to the base model.
        adapter_path: Path to the saved LoRA adapter.

    Returns:
        Tuple of (model with adapter, tokenizer).
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def main() -> None:
    """Run evaluation across all trained models."""
    print("=" * 70)
    print("PREFERENCE LEARNING METHOD COMPARISON")
    print("=" * 70)

    # Load evaluation prompts
    print(f"\nLoading {NUM_EVAL_PROMPTS} evaluation prompts...")
    prompts, chosen_responses, rejected_responses = load_eval_prompts(
        "./data/orca_dpo", NUM_EVAL_PROMPTS
    )
    print(f"Loaded {len(prompts)} prompts")

    # Load reward model
    rm_path = REWARD_MODEL_PATH
    if not Path(rm_path).exists():
        print(f"\nReward model not found at {rm_path}")
        print("Run the comparison pipeline first!")
        return

    reward_model, rm_tokenizer = load_reward_model(rm_path)

    # Score original chosen/rejected as baselines
    print("\nScoring original chosen responses (baseline)...")
    chosen_scores = score_responses(reward_model, rm_tokenizer, prompts, chosen_responses)
    avg_chosen = sum(chosen_scores) / len(chosen_scores)
    print(f"  Avg chosen score: {avg_chosen:.4f}")

    print("Scoring original rejected responses (baseline)...")
    rejected_scores = score_responses(reward_model, rm_tokenizer, prompts, rejected_responses)
    avg_rejected = sum(rejected_scores) / len(rejected_scores)
    print(f"  Avg rejected score: {avg_rejected:.4f}")

    # Evaluate each trained model
    results = {
        "Original Chosen": {"avg_score": avg_chosen, "scores": chosen_scores},
        "Original Rejected": {"avg_score": avg_rejected, "scores": rejected_scores},
    }

    for model_name, model_info in MODELS_TO_EVALUATE.items():
        adapter_path = model_info["adapter_path"]
        if not Path(adapter_path).exists():
            print(f"\n[SKIP] {model_name} - adapter not found at {adapter_path}")
            continue

        print(f"\n{'='*50}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*50}")

        print(f"  Loading model from {adapter_path}...")
        model, tokenizer = load_trained_model(
            model_info["base_model"], adapter_path
        )

        print(f"  Generating {len(prompts)} responses...")
        responses = generate_responses(model, tokenizer, prompts)

        print(f"  Scoring responses...")
        scores = score_responses(reward_model, rm_tokenizer, prompts, responses)
        avg_score = sum(scores) / len(scores)
        print(f"  Avg reward score: {avg_score:.4f}")

        results[model_name] = {
            "avg_score": avg_score,
            "scores": scores,
            "sample_responses": responses[:5],
        }

        # Free VRAM
        del model
        torch.cuda.empty_cache()

    # Print comparison table
    print("\n" + "=" * 70)
    print("FINAL COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Method':<30} {'Avg Reward Score':>15} {'vs Chosen':>12} {'vs Rejected':>12}")
    print("-" * 70)

    sorted_results = sorted(results.items(), key=lambda x: x[1]["avg_score"], reverse=True)
    for name, data in sorted_results:
        diff_chosen = data["avg_score"] - avg_chosen
        diff_rejected = data["avg_score"] - avg_rejected
        print(f"{name:<30} {data['avg_score']:>15.4f} {diff_chosen:>+12.4f} {diff_rejected:>+12.4f}")

    print("-" * 70)
    print(f"{'Baselines:':<30}")
    print(f"  Chosen (human preferred):    {avg_chosen:.4f}")
    print(f"  Rejected (human rejected):   {avg_rejected:.4f}")
    print(f"  Gap (chosen - rejected):     {avg_chosen - avg_rejected:.4f}")

    # Save results to JSON
    output_path = Path("./outputs/comparison/evaluation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable = {}
    for name, data in results.items():
        serializable[name] = {
            "avg_score": data["avg_score"],
            "num_samples": len(data["scores"]),
        }
        if "sample_responses" in data:
            serializable[name]["sample_responses"] = data["sample_responses"]

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
