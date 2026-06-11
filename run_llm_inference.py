"""
run_llm.py — Run LLM zero-shot / few-shot inference and save predictions.

Usage:
    python run_llm.py                              # both models, zero-shot, full set
    python run_llm.py --model Qwen --few_shot      # Qwen few-shot
    python run_llm.py --max_samples 500            # subset for quick testing
    python run_llm.py --demo                       # run demo sentences only
"""

import os
import sys
import json
import argparse
import random
import torch
import numpy as np
import re
import gc

sys.path.insert(0, os.path.dirname(__file__))

from config.config import (
    TEST_PATH, LLM_MODELS, LLM_PREDS_DIR,
    TRAIN_SEED, DEMO_SENTENCES,
)
from src.data_preprocessing import load_json, get_augmented_test, sample_stratified, verify_injection_stats
from src.llm_handler import load_llm, run_llm_inference, evaluate_llm, mask_with_llm, build_prompt
from src.performance_metrics import print_metrics, print_comparison_table

# Seeds 
random.seed(TRAIN_SEED)
torch.manual_seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)

os.makedirs(LLM_PREDS_DIR, exist_ok=True)


def run_demo(model, tokenizer, model_name, few_shot=False):
    """Run inference demo on fixed sentences and print results."""

    mode = "few-shot" if few_shot else "zero-shot"
    print(f"\n{'='*60}")
    print(f"  Demo: {model_name.split('/')[-1]} | {mode}")
    print(f"{'='*60}")

    for text in DEMO_SENTENCES:
        # Get raw LLM output
        prompt    = build_prompt(text, few_shot=few_shot)
        inputs    = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        output_text   = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Parse entities
        try:
            match    = re.search(r'\[.*?\]', output_text, re.DOTALL)
            entities = json.loads(match.group()) if match else []
        except Exception:
            entities = []
            
        masked = mask_with_llm(model, tokenizer, text, few_shot=few_shot)

        print(f"\n  Original : {text}")
        print(f"  Entities : {entities}")
        print(f"  Masked   : {masked}")
        print(f"  {'-'*58}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       type=str, default=None,
                        help="Model name substring to filter (e.g. 'Qwen' or 'Llama')")
    parser.add_argument("--few_shot",    action="store_true",
                        help="Run few-shot instead of zero-shot")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit test samples (default: full set)")
    parser.add_argument("--demo",        action="store_true",
                        help="Run demo sentences only (no full eval)")
    args = parser.parse_args()

    models = LLM_MODELS
    if args.model:
        models = [m for m in LLM_MODELS if args.model.lower() in m.lower()]
        if not models:
            print(f"No model found matching '{args.model}'")
            return

    raw_test       = load_json(TEST_PATH)
    augmented_test = get_augmented_test(raw_test)
    verify_injection_stats(augmented_test, "Augmented Test")

    eval_data = augmented_test
    if args.max_samples:
        eval_data = sample_stratified(augmented_test, args.max_samples)
        print(f"  Using {len(eval_data)}/{len(augmented_test)} samples (stratified)")
    else:
        print(f"  Using full test set: {len(eval_data)} samples")

    all_results = {}
    mode        = "FewShot" if args.few_shot else "ZeroShot"

    for model_name in models:
        short_name       = model_name.split("/")[-1]
        model, tokenizer = load_llm(model_name)

        if args.demo:
            run_demo(model, tokenizer, model_name, few_shot=args.few_shot)
        else:
            label = f"{short_name[:12]}-{mode}"

            print(f"\n{'█'*60}")
            print(f"  {short_name} | {mode} | n={len(eval_data)}")
            print(f"{'█'*60}")

            preds, mal = run_llm_inference(
                model, tokenizer, eval_data, few_shot=args.few_shot
            )
            metrics = evaluate_llm(preds, eval_data)
            print_metrics(metrics, split=f"{short_name} | {mode} | Augmented")
            all_results[f"{label}-Augmented"] = metrics

            # Save results
            results_path = os.path.join(LLM_PREDS_DIR, f"{short_name}_{mode}_results.json")
            with open(results_path, "w") as f:
                json.dump({
                    "model":         model_name,
                    "mode":          mode,
                    "total_samples": len(eval_data),
                    "augmented":     metrics,
                    "malformed":     mal,
                }, f, indent=2)
            print(f"  Saved → {results_path}")

        # Free GPU memory before loading next model
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Freed GPU memory after {short_name}")

    if all_results:
        print_comparison_table(all_results)

    print("\nLLM inference complete.")


if __name__ == "__main__":
    main()
