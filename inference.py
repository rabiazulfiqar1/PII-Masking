"""
inference.py — Interactive PII masking demo using trained models.

Usage:
    python inference.py --model bert
    python inference.py --model deberta
    python inference.py --model llm --llm_name Qwen/Qwen2.5-1.5B-Instruct
    python inference.py --model llm --llm_name Qwen/Qwen2.5-1.5B-Instruct --few_shot
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config.config import BERT_PATH, DEBERTA_PATH, DEMO_SENTENCES
from src.transformer_engine import load_encoder_pipeline, mask_with_encoder
from src.llm_handler import load_llm, mask_with_llm


def demo_encoder(model_path, label):
    device = 0 if torch.cuda.is_available() else -1
    print(f"\nLoading {label} from {model_path}...")
    ner_pipe = load_encoder_pipeline(model_path, device=device)

    print(f"\n{'='*60}")
    print(f"  {label} Inference Demo")
    print(f"{'='*60}")

    for text in DEMO_SENTENCES:
        masked = mask_with_encoder(ner_pipe, text)
        print(f"\n  Original : {text}")
        print(f"  Masked   : {masked}")


def demo_llm(model_name, few_shot=False):
    model, tokenizer = load_llm(model_name)
    mode = "few-shot" if few_shot else "zero-shot"

    print(f"\n{'='*60}")
    print(f"  {model_name.split('/')[-1]} | {mode} Inference Demo")
    print(f"{'='*60}")

    for text in DEMO_SENTENCES:
        masked = mask_with_llm(model, tokenizer, text, few_shot=few_shot)
        print(f"\n  Original : {text}")
        print(f"  Masked   : {masked}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    choices=["bert", "deberta", "llm"], required=True)
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model name for LLM")
    parser.add_argument("--few_shot", action="store_true",
                        help="Use few-shot prompting (LLM only)")
    args = parser.parse_args()

    if args.model == "bert":
        demo_encoder(BERT_PATH, "BERT")
    elif args.model == "deberta":
        demo_encoder(DEBERTA_PATH, "DeBERTa")
    else:
        demo_llm(args.llm_name, few_shot=args.few_shot)


if __name__ == "__main__":
    main()