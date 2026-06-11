"""
train.py — Train BERT and/or DeBERTa for PII NER.

Usage:
    python train.py --model bert
    python train.py --model deberta
    python train.py --model both
"""

import os
import sys
import argparse
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from config.config import (
    DATA_PATH, BERT_PATH, DEBERTA_PATH,
    TRAIN_SEED,
)
from src.data_preprocessing import load_json, preprocess_data, preprocess_for_padding
from src.transformer_engine import train_encoder

# Seeds 
random.seed(TRAIN_SEED)
torch.manual_seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["bert", "deberta", "both"],
                        default="both", help="Which model to train")
    parser.add_argument("--eda", action="store_true",
                        help="Print EDA statistics before training")
    args = parser.parse_args()

    print(f"\nLoading training data from {DATA_PATH}...")
    raw_train = load_json(DATA_PATH)
    print(f"  Loaded {len(raw_train)} entries")

    if args.eda:
        print("\n--- EDA ---")
        preprocess_data(raw_train)
        preprocess_for_padding(raw_train)

    models_to_train = []
    if args.model == "both":
        models_to_train = [("bert", BERT_PATH), ("deberta", DEBERTA_PATH)]
    elif args.model == "bert":
        models_to_train = [("bert", BERT_PATH)]
    else:
        models_to_train = [("deberta", DEBERTA_PATH)]

    for model_key, save_path in models_to_train:
        train_encoder(model_key, raw_train, save_path)
        print(f"\n  Model saved → {save_path}")

    print("\nAll training complete.")


if __name__ == "__main__":
    main()
