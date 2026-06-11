"""
config.py — Central configuration for PII Masking project.
All paths, hyperparameters, and model settings live here.
"""

import os
import zipfile

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH  = os.path.join(BASE_DIR, "data", "raw", "data.json")
TEST_PATH  = os.path.join(BASE_DIR, "data", "raw", "test_data.json")

AUG_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "augmented_train_data.json")
AUG_TEST_PATH  = os.path.join(BASE_DIR, "data", "processed", "augmented_test_data.json")

# Trained model checkpoints
BERT_PATH    = os.path.join(BASE_DIR, "models", "bert_pii_model")
DEBERTA_PATH = os.path.join(BASE_DIR, "models", "deberta_pii_model")

# Auto-extract zipped model checkpoints if directory doesn't exist but .zip does
for _model_path in [BERT_PATH, DEBERTA_PATH]:
    _zip_path = _model_path + ".zip"
    if not os.path.isdir(_model_path) and os.path.isfile(_zip_path):
        print(f"  Extracting {_zip_path} → {_model_path}/")
        with zipfile.ZipFile(_zip_path, "r") as zf:
            zf.extractall(os.path.dirname(_model_path))

LLM_PREDS_DIR = os.path.join(BASE_DIR, "results", "llm_predictions")
RESULTS_DIR   = os.path.join(BASE_DIR, "results")

LABELS   = ["O", "B-PER", "I-PER", "B-EMAIL", "I-EMAIL"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}


EMAIL_INJECTION_PERCENTAGE = 0.25
TRAIN_SEED = 42   # seed used during training injection
TEST_SEED  = 99   # different seed for test injection (unseen patterns)

EMAIL_DOMAINS  = ["gmail.com", "yahoo.com", "outlook.com",
                  "hotmail.com", "university.edu", "company.org"]
DOMAIN_WEIGHTS = [0.30, 0.18, 0.16, 0.12, 0.14, 0.10]

ENCODER_CONFIG = {
    "bert": {
        "model_name":   "bert-base-cased",
        "lr":           2e-5,
        "batch_size":   16,
        "max_epochs":   5,
        "patience":     2,
        "clip_norm":    0.5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_length":   128,
        "weighted_loss": True,
    },
    "deberta": {
        "model_name":   "microsoft/deberta-v3-base",
        "lr":           1e-5,
        "batch_size":   16,
        "max_epochs":   5,
        "patience":     2,
        "clip_norm":    0.5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_length":   128,
        "eps":          1e-6,
        "weighted_loss": False,
    },
}

# Weighted Loss 
# Token counts from training data:
# O: 653311  B-PER: 40264  I-PER: 29466  B-EMAIL: 7128  I-EMAIL: 0
RAW_WEIGHTS = [
    1.0,                   # O       — dominant class
    653311 / 40264,        # B-PER   = 16.23
    653311 / 29466,        # I-PER   = 22.17
    653311 / 7128,         # B-EMAIL = 91.65
    1.0,                   # I-EMAIL — 0 training samples
]

LLM_MODELS = [
    # "meta-llama/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

LLM_CONFIG = {
    "max_new_tokens": 256,
    "temperature":    0.1,
    "batch_size":     8,
    "max_samples":    None,   # None = full test set; set int for subset
}

ZERO_SHOT_PROMPT = """You are a Named Entity Recognition system. Your only job is to extract person names and email addresses.

Task: Extract all person names and email addresses from the sentence below.

Output format: A JSON list of objects. Each object has exactly two keys:
- "entity": the exact text as it appears in the sentence
- "type": MUST be exactly "PER" for person names or "EMAIL" for email addresses

Rules:
- Use ONLY "PER" or "EMAIL" as type values. Nothing else.
- Extract the EXACT text span from the sentence, do not modify it
- If no person names or emails exist, return []
- Return ONLY the JSON list. No explanation, no code, no extra text.

Sentence: "{sentence}"

Output:"""

FEW_SHOT_PROMPT = '''You are performing Named Entity Recognition (NER).

Your task:
Identify ALL person names and email addresses in the sentence.
Return ONLY a valid JSON list of objects with:
- "entity": exact text span from the sentence
- "type": either "PER" or "EMAIL"

Rules:
- Extract the EXACT substring as it appears in the sentence
- Do NOT hallucinate entities that are not present
- If no entities exist, return []
- Output JSON only, no explanation

Example 1:
Sentence: "John Smith emailed sarah@gmail.com yesterday."
Output:
[
  {{"entity": "John Smith", "type": "PER"}},
  {{"entity": "sarah@gmail.com", "type": "EMAIL"}}
]

Example 2:
Sentence: "Mary met Ahmed Khan in Islamabad."
Output:
[
  {{"entity": "Mary", "type": "PER"}},
  {{"entity": "Ahmed Khan", "type": "PER"}}
]

Example 3:
Sentence: "There are no entities here."
Output:
[]

Now analyze:

Sentence: "{sentence}"

Output:
'''

DEMO_SENTENCES = [
    "Contact John Smith at john.smith@gmail.com for details.",
    "Please reach out to Sarah Connor at sarah99@university.edu.",
    "The meeting is scheduled for Monday at 3pm in room 5.",
    "Brad Wilk and Chris Cornell founded Audioslave.",
    "Rabia Zulfiqar and Talha can be contacted at techni@nonprofit.org",
    "Saraa can be reached at sara_z@gmail.com",
]