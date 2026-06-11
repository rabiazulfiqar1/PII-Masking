"""
main.py — Single entry point for the PII Masking pipeline.

Stages:
  1. Data Preparation   — Load data, inspect, inject synthetic emails
  2. Training           — Fine-tune encoder models (BERT / DeBERTa)
  3. Evaluation         — Evaluate encoders + LLM predictions, store comparison
  4. Inference Demo     — Mask PII on sample sentences

Usage:
    python main.py                          # full pipeline (train + eval + demo)
    python main.py --skip_train             # skip training (use saved models)
    python main.py --skip_llm               # skip LLM evaluation
    python main.py --model bert             # train only BERT
    python main.py --model deberta          # train only DeBERTa
    python main.py --eval_only              # evaluation + demo only
    python main.py --demo_only              # inference demo only
"""

import os
import sys
import json
import argparse
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    DATA_PATH, TEST_PATH,
    BERT_PATH, DEBERTA_PATH,
    LLM_PREDS_DIR, RESULTS_DIR,
    TRAIN_SEED, DEMO_SENTENCES,
)
from src.data_preprocessing import (
    load_json,
    preprocess_data, preprocess_for_padding,
    get_augmented_train, get_augmented_test,
    verify_injection_stats,
)
from src.transformer_engine import (
    train_encoder, evaluate_on_test,
    load_encoder_pipeline, mask_with_encoder,
)
from src.performance_metrics import print_metrics, print_comparison_table

# Seeds 
random.seed(TRAIN_SEED)
torch.manual_seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)

def stage_data_preparation():
    """Load, inspect, and augment the dataset."""
    print("\n" + "=" * 70)
    print("  STAGE 1 — Data Preparation")
    print("=" * 70)

    # Load raw data 
    print(f"\n  Loading training data from {DATA_PATH}...")
    raw_train = load_json(DATA_PATH)
    print(f"  Loaded {len(raw_train)} training entries")

    print(f"\n  Loading test data from {TEST_PATH}...")
    raw_test = load_json(TEST_PATH)
    print(f"  Loaded {len(raw_test)} test entries")

    # EDA
    print("\n  --- Training Data EDA ---")
    preprocess_data(raw_train)
    preprocess_for_padding(raw_train)

    print("\n  --- Test Data EDA ---")
    preprocess_data(raw_test)

    # Augment with synthetic emails
    print("\n  Augmenting training data with synthetic emails...")
    aug_train = get_augmented_train(raw_train)
    verify_injection_stats(aug_train, label="Augmented Train")

    print("\n  Augmenting test data with synthetic emails...")
    aug_test = get_augmented_test(raw_test)
    verify_injection_stats(aug_test, label="Augmented Test")

    print("\n  Data preparation complete.")
    return raw_train, raw_test, aug_test


def stage_training(raw_train, model_key="both"):
    """Fine-tune encoder models on augmented data."""
    print("\n" + "=" * 70)
    print("  STAGE 2 — Model Training")
    print("=" * 70)

    models_to_train = []
    if model_key == "both":
        models_to_train = [("bert", BERT_PATH), ("deberta", DEBERTA_PATH)]
    elif model_key == "bert":
        models_to_train = [("bert", BERT_PATH)]
    elif model_key == "deberta":
        models_to_train = [("deberta", DEBERTA_PATH)]

    for key, save_path in models_to_train:
        print(f"\n  Training {key.upper()} → {save_path}")
        train_encoder(key, raw_train, save_path)
        print(f"  Model saved → {save_path}")

    print("\n  Training complete.")

def stage_evaluation(raw_test, aug_test, skip_llm=False):
    """Evaluate all models and produce comparison table."""
    print("\n" + "=" * 70)
    print("  STAGE 3 — Model Evaluation")
    print("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}

    for model_key, model_path, label in [
        ("bert",    BERT_PATH,    "BERT"),
        ("deberta", DEBERTA_PATH, "DeBERTa"),
    ]:
        if not os.path.exists(model_path):
            print(f"\n  Skipping {label} — model not found at {model_path}")
            continue

        print(f"\n{'=' * 60}")
        print(f"  Evaluating: {label}")
        print(f"{'=' * 60}")

        official_m, augmented_m = evaluate_on_test(
            model_path, raw_test, aug_test, model_key=model_key
        )

        all_results[f"{label}-Official"]  = official_m
        all_results[f"{label}-Augmented"] = augmented_m

        save_path = os.path.join(RESULTS_DIR, f"{label.lower()}_results.json")
        with open(save_path, "w") as f:
            json.dump({"official": official_m, "augmented": augmented_m}, f, indent=2)
        print(f"  Saved → {save_path}")

    if not skip_llm:
        print(f"\n{'=' * 60}")
        print("  Loading LLM Predictions")
        print(f"{'=' * 60}")

        if os.path.exists(LLM_PREDS_DIR):
            pred_files = [f for f in os.listdir(LLM_PREDS_DIR) if f.endswith("_results.json")]
            for filename in sorted(pred_files):
                filepath = os.path.join(LLM_PREDS_DIR, filename)
                with open(filepath) as f:
                    saved = json.load(f)
                label = filename.replace("_results.json", "")
                if "augmented" in saved:
                    print_metrics(saved["augmented"], split=f"{label} | Augmented")
                    all_results[f"{label}-Augmented"] = saved["augmented"]
        else:
            print("  No LLM predictions found. Run run_llm_inference.py first.")

    if all_results:
        print_comparison_table(all_results)

        combined_path = os.path.join(RESULTS_DIR, "all_results.json")
        with open(combined_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"  Combined results saved → {combined_path}")

    print("\n  Evaluation complete.")
    return all_results

def stage_inference_demo():
    """Run PII masking demo on sample sentences using available models."""
    print("\n" + "=" * 70)
    print("  STAGE 4 — Inference Demo")
    print("=" * 70)

    device = 0 if torch.cuda.is_available() else -1

    for model_path, label in [
        (BERT_PATH,    "BERT"),
        (DEBERTA_PATH, "DeBERTa"),
    ]:
        if not os.path.exists(model_path):
            print(f"\n  Skipping {label} — model not found at {model_path}")
            continue

        print(f"\n  Loading {label} pipeline...")
        ner_pipe = load_encoder_pipeline(model_path, device=device)

        print(f"\n  {'-' * 58}")
        print(f"  {label} Inference Demo")
        print(f"  {'-' * 58}")

        for text in DEMO_SENTENCES:
            masked = mask_with_encoder(ner_pipe, text)
            print(f"\n    Original : {text}")
            print(f"    Masked   : {masked}")

    print("\n  Inference demo complete.")

def main():
    parser = argparse.ArgumentParser(
        description="PII Masking Pipeline — Train, Evaluate, and Demo"
    )
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training (use saved models)")
    parser.add_argument("--skip_llm", action="store_true",
                        help="Skip LLM evaluation")
    parser.add_argument("--model", choices=["bert", "deberta", "both"],
                        default="both", help="Which encoder to train")
    parser.add_argument("--eval_only", action="store_true",
                        help="Only run evaluation + demo (skip data prep & training)")
    parser.add_argument("--demo_only", action="store_true",
                        help="Only run inference demo")
    args = parser.parse_args()

    if args.demo_only:
        stage_inference_demo()
        return

    if args.eval_only:
        raw_test = load_json(TEST_PATH)
        aug_test = get_augmented_test(raw_test)
        stage_evaluation(raw_test, aug_test, skip_llm=args.skip_llm)
        stage_inference_demo()
        return

    # Stage 1 — Data Preparation
    raw_train, raw_test, aug_test = stage_data_preparation()

    # Stage 2 — Training
    if not args.skip_train:
        stage_training(raw_train, model_key=args.model)
    else:
        print("\n  Skipping training (--skip_train)")

    # Stage 3 — Evaluation
    stage_evaluation(raw_test, aug_test, skip_llm=args.skip_llm)

    # Stage 4 — Inference Demo
    stage_inference_demo()

    print("\n" + "=" * 70)
    print("  Pipeline complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
