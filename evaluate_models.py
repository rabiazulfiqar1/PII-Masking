"""
evaluate.py — Full evaluation pipeline:
  1. Evaluate BERT and DeBERTa on official + augmented test sets
  2. Load saved LLM predictions and evaluate
  3. Print unified comparison table

Usage:
    python evaluate.py                    # evaluate all models
    python evaluate.py --skip_llm         # skip LLM (if no predictions saved)
"""

import os
import sys
import json
import argparse
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from config.config import (
    TEST_PATH, BERT_PATH, DEBERTA_PATH,
    LLM_PREDS_DIR, RESULTS_DIR,
    TRAIN_SEED,
)
from src.data_preprocessing import load_json, get_augmented_test, verify_injection_stats
from src.transformer_engine import evaluate_on_test
from src.performance_metrics import print_metrics, print_comparison_table

# Seeds 
random.seed(TRAIN_SEED)
torch.manual_seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)

os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_encoders(raw_test, augmented_test):
    """Evaluate BERT return metrics dicts."""
    results = {}

    for model_key, model_path, label in [
        ("bert",    BERT_PATH,    "BERT"),
        ("deberta", DEBERTA_PATH, "DeBERTa"),
    ]:
        if not os.path.exists(model_path):
            print(f"  Skipping {label} — model not found at {model_path}")
            continue

        print(f"\n{'='*60}")
        print(f"  Evaluating: {label}")
        print(f"{'='*60}")

        official_m, augmented_m = evaluate_on_test(
            model_path, raw_test, augmented_test, model_key=model_key
        )

        results[f"{label}-Official"]  = official_m
        results[f"{label}-Augmented"] = augmented_m

        # Save per-model results
        save_path = os.path.join(RESULTS_DIR, f"{label.lower()}_results.json")
        with open(save_path, "w") as f:
            json.dump({"official": official_m, "augmented": augmented_m}, f, indent=2)
        print(f"  Saved → {save_path}")

    return results


def evaluate_llm_predictions():
    """
    Load pre-computed LLM predictions from disk and evaluate.
    Predictions are saved by run_llm.py as JSON lists of BIO tag sequences.
    """
    results = {}

    if not os.path.exists(LLM_PREDS_DIR):
        print("  No LLM predictions directory found. Run run_llm.py first.")
        return results

    pred_files = [f for f in os.listdir(LLM_PREDS_DIR) if f.endswith("_results.json")]
    if not pred_files:
        print("  No LLM result files found in", LLM_PREDS_DIR)
        return results

    for filename in sorted(pred_files):
        filepath = os.path.join(LLM_PREDS_DIR, filename)
        with open(filepath) as f:
            saved = json.load(f)

        label = filename.replace("_results.json", "")
        print(f"\n  LLM Results: {label}")

        if "official" in saved:
            print_metrics(saved["official"], split=f"{label} | Official")
            results[f"{label}-Official"] = saved["official"]

        if "augmented" in saved:
            print_metrics(saved["augmented"], split=f"{label} | Augmented")
            results[f"{label}-Augmented"] = saved["augmented"]

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_llm", action="store_true",
                        help="Skip LLM evaluation")
    parser.add_argument("--augmented_only", action="store_true",
                        help="Only show augmented test results in comparison")
    args = parser.parse_args()

    print(f"\nLoading test data from {TEST_PATH}...")
    raw_test = load_json(TEST_PATH)
    print(f"  Official test samples: {len(raw_test)}")

    augmented_test = get_augmented_test(raw_test)
    verify_injection_stats(augmented_test, label="Augmented Test")

    # Encoder evaluation 
    print("\n" + "="*60)
    print("  ENCODER MODELS")
    print("="*60)
    encoder_results = evaluate_encoders(raw_test, augmented_test)

    # LLM evaluation
    llm_results = {}
    if not args.skip_llm:
        print("\n" + "="*60)
        print("  LLM MODELS")
        print("="*60)
        llm_results = evaluate_llm_predictions()

    # Unified comparison table 
    all_results = {**encoder_results, **llm_results}

    if args.augmented_only:
        all_results = {k: v for k, v in all_results.items() if "Augmented" in k}

    if all_results:
        print_comparison_table(all_results)

        # Save combined results
        combined_path = os.path.join(RESULTS_DIR, "all_results.json")
        with open(combined_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Combined results saved → {combined_path}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
