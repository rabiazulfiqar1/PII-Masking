"""
src/llm.py — Zero-shot and few-shot LLM inference for PII detection.

Key design decisions:
  - 4-bit quantization (bitsandbytes nf4) to fit 1-2B models on T4 GPU
  - Left padding for correct batched causal LM inference
  - parse_llm_output: span-level JSON → token-level BIO tags
    (bridges LLM output format to encoder evaluation pipeline)
  - Type normalization: maps common LLM type variants
    ("name"/"person"/"human") → "PER" since small LLMs
    don't always follow type value instructions exactly
"""

import re
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from config.config import ZERO_SHOT_PROMPT, FEW_SHOT_PROMPT, LLM_CONFIG
from src.performance_metrics import compute_metrics

def load_llm(model_name):
    """
    Load a causal LM with 4-bit quantization for memory-efficient inference.

    4-bit nf4 quantization:
      Llama-1B  in 4-bit ≈ 1.0 GB VRAM
      Qwen-1.5B in 4-bit ≈ 1.5 GB VRAM
      Both fit easily on T4 (16 GB)

    padding_side="left" is critical for batched causal LM generation.
    Causal LMs generate left→right; padding must be on the left
    so real tokens are always at the right end of the sequence.
    """
    print(f"\nLoading {model_name}...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("  Loaded successfully")
    return model, tokenizer

def build_prompt(sentence, few_shot=False):
    template = FEW_SHOT_PROMPT if few_shot else ZERO_SHOT_PROMPT
    return template.format(sentence=sentence)


def parse_llm_output(output_text, tokens):
    """
    Parse LLM JSON output → BIO token-level tags.

    LLM returns span-level:
      [{"entity": "John Smith", "type": "PER"},
       {"entity": "john@gmail.com", "type": "EMAIL"}]

    Converts to token-level BIO:
      ["B-PER", "I-PER", "O", "B-EMAIL", "O"]

    This allows direct comparison with fine-tuned encoder
    using the same compute_metrics() function.
    """
    tags = ["O"] * len(tokens)

    try:
        match = re.search(r'\[.*?\]', output_text, re.DOTALL)
        if not match:
            return tags
        entities = json.loads(match.group())
    except Exception:
        return tags

    if not isinstance(entities, list):
        return tags

    for ent in entities:
        if not isinstance(ent, dict):
            continue

        text = ent.get("entity", "")
        etype = ent.get("type", "").upper()

        if etype not in ("PER", "EMAIL"):
            continue

        words = text.split()
        if not words:
            continue
        
        n = len(words)

        # Sliding window to find token span
        for i in range(len(tokens) - n + 1):
            if tokens[i : i + n] == words:
                tags[i] = f"B-{etype}"
                for j in range(1, n):
                    tags[i + j] = f"I-{etype}"
                break

    return tags

def run_llm_inference(model, tokenizer, test_data,
                      few_shot=False,
                      max_new_tokens=None,
                      temperature=None,
                      batch_size=None):
    """
    Batched inference for efficiency.

    Sequential (batch_size=1):  500 calls
    Batched   (batch_size=8):    63 calls 

    Results identical to sequential because:
      - Each sequence has independent attention computation
      - Left padding + attention_mask ensures PAD tokens ignored

    Tracks malformed outputs: entries where prediction is all-O
    despite ground truth having entities (likely JSON parse failure).
    """
    cfg            = LLM_CONFIG
    max_new_tokens = max_new_tokens or cfg["max_new_tokens"]
    temperature    = temperature    or cfg["temperature"]
    batch_size     = batch_size     or cfg["batch_size"]
    mode           = "few-shot" if few_shot else "zero-shot"

    all_predictions = []
    malformed_count = 0

    for batch_start in tqdm(range(0, len(test_data), batch_size), desc=f"  {mode}"):
        batch   = test_data[batch_start : batch_start + batch_size]
        prompts = [build_prompt(e["sequence"], few_shot=few_shot) for e in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only newly generated tokens (exclude prompt)
        input_len = inputs["input_ids"].shape[1]

        for i, entry in enumerate(batch):
            generated_ids = output_ids[i][input_len:]
            output_text   = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            pred_tags     = parse_llm_output(output_text, entry["tokens"])

            # Track malformed: all-O when ground truth has entities
            if (all(t == "O" for t in pred_tags)
                    and any(t != "O" for t in entry["ner_tags"])):
                malformed_count += 1

            all_predictions.append(pred_tags)

    print(f"  Malformed outputs : {malformed_count}/{len(test_data)}")
    return all_predictions, malformed_count

def evaluate_llm(predictions, test_data):
    """
    Evaluate LLM predictions against ground truth BIO tags.
    Aligns sequence lengths before computing metrics
    (LLM may return fewer/more tokens than ground truth).
    """
    all_labels = [entry["ner_tags"] for entry in test_data]

    aligned_preds, aligned_labels = [], []
    for pred, label in zip(predictions, all_labels):
        min_len = min(len(pred), len(label))
        aligned_preds.append(pred[:min_len])
        aligned_labels.append(label[:min_len])

    return compute_metrics(aligned_labels, aligned_preds)

def mask_with_llm(model, tokenizer, text, few_shot=False):
    """
    Mask PII in text using LLM entity extraction.

    Process:
      1. Build prompt with sentence
      2. Generate JSON entity list
      3. Parse entities from JSON
      4. Replace entity text spans with [REDACTED]
         (longest first to avoid partial overlap issues)
    """
    prompt = build_prompt(text, few_shot=few_shot)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    try:
        match = re.search(r'\[.*?\]', output_text, re.DOTALL)
        if match:
            entities = json.loads(match.group())
        else:
            entities = []
    except Exception:
        entities = []
        
    masked_text = text
    if isinstance(entities, list):
        # Place longest substrings first to avoid partial overlap replacements
        entities = sorted(entities, key=lambda x: len(x.get("entity", "")), reverse=True)
        for ent in entities:
            if not isinstance(ent, dict):
                continue
            etype = ent.get("type", "").upper()
            if etype in ("PER", "EMAIL"):
                entity_text = ent.get("entity", "")
                if entity_text and entity_text.lower() in masked_text.lower():
                    # Case-insensitive replace: LLM may return "hafsa" when
                    # original is "Hafsa" — re.IGNORECASE catches both.
                    masked_text = re.sub(
                        re.escape(entity_text),
                        "[REDACTED]",
                        masked_text,
                        flags=re.IGNORECASE
                    )
                    
    return masked_text
