"""
src/data.py — Data loading, email injection, train/val split,
              augmented data caching, and Dataset class.
"""

import os
import json
import copy
import random
import torch
import numpy as np
from collections import Counter
from torch.utils.data import Dataset

from config.config import (
    EMAIL_DOMAINS, DOMAIN_WEIGHTS,
    EMAIL_INJECTION_PERCENTAGE,
    TRAIN_SEED, TEST_SEED,
    AUG_TRAIN_PATH, AUG_TEST_PATH,
    LABELS,
)

def load_json(filepath):
    with open(filepath, 'r', encoding="utf-8") as f:
        return json.load(f)

def save_json(data, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  Saved {len(data)} entries → {filepath}")

def preprocess_data(data):
    """Print basic EDA statistics for the dataset."""
    
    print(f"Rows     : {len(data)}")
    print(f"Columns  : {len(data[0].keys()) if data else 0}")

    all_tags = [tag for row in data for tag in row["ner_tags"]]
    print(f"Tag dist : {dict(Counter(all_tags))}")

    missing = {k: sum(1 for row in data if row.get(k) is None) for k in data[0].keys()}
    print(f"Missing  : {missing}")

    empty = sum(1 for row in data if len(row["tokens"]) == 0 or len(row["ner_tags"]) == 0)
    print(f"Empty rows       : {empty}")

    mismatch = sum(1 for row in data if len(row["tokens"]) != len(row["ner_tags"]))
    print(f"Mismatched rows  : {mismatch}")

    cnt_emails = sum(1 for e in data if "B-EMAIL" in e["ner_tags"])
    print(f"Entries w/ email : {cnt_emails}")

def preprocess_for_padding(data):
    """Print sequence length statistics."""
    
    lengths = [len(e["tokens"]) for e in data]
    print(f"Min/Max/Mean/Std : {np.min(lengths)} / {np.max(lengths)} / "
          f"{np.mean(lengths):.1f} / {np.std(lengths):.1f}")
    print(f"Entries > 128    : {sum(s > 128 for s in lengths)}")

def verify_injection_stats(data, label="Data"):
    """Print tag distribution after email injection."""
    
    all_tags = [tag for row in data for tag in row["ner_tags"]]
    counts   = Counter(all_tags)
    print(f"\n--- {label} Statistics ---")
    for lbl in LABELS:
        print(f"  {lbl:<12}: {counts.get(lbl, 0)}")
    if counts.get("B-EMAIL", 0) > 0:
        ratio = counts["O"] / counts["B-EMAIL"]
        print(f"  Imbalance (O:B-EMAIL) = {ratio:.2f}:1")

def _generate_email(f_name, l_name):
    f_name, l_name = f_name.lower(), l_name.lower()
    patterns   = [f"{f_name}.{l_name}", f"{f_name}_{l_name}",
                  f"{f_name}{l_name[0]}", f"{f_name[0]}{l_name}"]
    local_part = random.choice(patterns)
    if random.random() < 0.27:
        local_part += str(random.randint(1, 99))
    domain = random.choices(EMAIL_DOMAINS, weights=DOMAIN_WEIGHTS, k=1)[0]
    return f"{local_part}@{domain}"

def _find_person_entities(tokens, tags):
    entities = []
    for i, tag in enumerate(tags):
        if tag == "B-PER":
            name = [tokens[i]]
            j    = i + 1
            while j < len(tokens) and tags[j] == "I-PER":
                name.append(tokens[j])
                j += 1
            entities.append({"name": name, "end": j})
    return entities

def inject_emails_into_data(data, percentage=EMAIL_INJECTION_PERCENTAGE):
    """
    Inject synthetic emails into percentage% of entries that contain a person name.
    Format: person_tokens + ( email ) → ner_tags: [..., O, B-EMAIL, O, ...]
    """
    modified_data    = []
    valid_indices    = [i for i, e in enumerate(data) if "B-PER" in e["ner_tags"]]
    selected_indices = set(random.sample(valid_indices, int(len(valid_indices) * percentage)))

    for i, entry in enumerate(data):
        if i in selected_indices:
            entities = _find_person_entities(entry["tokens"], entry["ner_tags"])
            if entities:
                ent   = random.choice(entities)
                email = _generate_email(ent["name"][0], ent["name"][-1])
                mod   = copy.deepcopy(entry)
                mod["tokens"]   = (entry["tokens"][:ent["end"]]
                                   + ["(", email, ")"]
                                   + entry["tokens"][ent["end"]:])
                mod["ner_tags"] = (entry["ner_tags"][:ent["end"]]
                                   + ["O", "B-EMAIL", "O"]
                                   + entry["ner_tags"][ent["end"]:])
                # Rebuild sequence to include the injected email
                mod["sequence"] = " ".join(mod["tokens"])
                modified_data.append(mod)
                continue
        modified_data.append(copy.deepcopy(entry))
    return modified_data


def get_augmented_train(raw_train):
    """
    Load augmented training data if exists,
    otherwise inject emails and save to disk.
    Uses TRAIN_SEED for reproducibility.
    """
    if os.path.exists(AUG_TRAIN_PATH):
        print(f"  Loading augmented train → {AUG_TRAIN_PATH}")
        return load_json(AUG_TRAIN_PATH)

    print("  Augmented train not found. Running injection...")
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    augmented = inject_emails_into_data(raw_train)
    save_json(augmented, AUG_TRAIN_PATH)
    verify_injection_stats(augmented, label="Augmented Train")
    return augmented

def get_augmented_test(raw_test):
    """
    Load augmented test data if exists,
    otherwise inject emails and save to disk.
    Uses TEST_SEED (different from train) to ensure unseen email patterns.
    """
    if os.path.exists(AUG_TEST_PATH):
        print(f"  Loading augmented test → {AUG_TEST_PATH}")
        return load_json(AUG_TEST_PATH)

    print("  Augmented test not found. Running injection...")
    random.seed(TEST_SEED)
    np.random.seed(TEST_SEED)
    torch.manual_seed(TEST_SEED)

    augmented = inject_emails_into_data(raw_test)
    save_json(augmented, AUG_TEST_PATH)
    verify_injection_stats(augmented, label="Augmented Test")

    # Restore train seed
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    return augmented

def split_train_val(data, val_ratio=0.15):
    """
    Stratified split that preserves proportions of:
      - entries with emails
      - entries with names only
      - entries with no entities
    """
    has_email    = [e for e in data if "B-EMAIL" in e["ner_tags"]]
    has_per_only = [e for e in data if "B-PER"   in e["ner_tags"]
                    and "B-EMAIL" not in e["ner_tags"]]
    no_entities  = [e for e in data if "B-PER"   not in e["ner_tags"]
                    and "B-EMAIL" not in e["ner_tags"]]

    random.shuffle(has_email)
    random.shuffle(has_per_only)
    random.shuffle(no_entities)

    val_email = max(1, int(len(has_email)    * val_ratio)) if has_email    else 0
    val_per   = max(1, int(len(has_per_only) * val_ratio)) if has_per_only else 0
    val_none  = max(1, int(len(no_entities)  * val_ratio)) if no_entities  else 0

    val_data   = has_email[:val_email]   + has_per_only[:val_per]   + no_entities[:val_none]
    train_data = has_email[val_email:]   + has_per_only[val_per:]   + no_entities[val_none:]

    random.shuffle(val_data)
    random.shuffle(train_data)

    print("\n--- Split Statistics ---")
    print(f"  Train : {len(train_data)} | Val : {len(val_data)}")
    print(f"  Train emails : {sum(1 for e in train_data if 'B-EMAIL' in e['ner_tags'])}")
    print(f"  Val   emails : {sum(1 for e in val_data   if 'B-EMAIL' in e['ner_tags'])}")
    print(f"  Train PER    : {sum(1 for e in train_data if 'B-PER'   in e['ner_tags'])}")
    print(f"  Val   PER    : {sum(1 for e in val_data   if 'B-PER'   in e['ner_tags'])}")

    return train_data, val_data

def _align_labels_with_tokens(labels, word_ids, label2id):
    new_labels  = []
    current_word = None
    for word_id in word_ids:
        if word_id is None:
            new_labels.append(-100)
        elif word_id != current_word:
            new_labels.append(label2id[labels[word_id]])
            current_word = word_id
        else:
            new_labels.append(-100)
    return new_labels

class PII_NER_Dataset(Dataset):
    def __init__(self, data, tokenizer, label2id, max_length=128):
        self.data       = data
        self.tokenizer  = tokenizer
        self.label2id   = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry    = self.data[idx]
        encoding = self.tokenizer(
            entry["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
        )
        encoding.pop("token_type_ids", None)
        aligned_labels = _align_labels_with_tokens(
            entry["ner_tags"], encoding.word_ids(), self.label2id
        )
        item           = {k: torch.tensor(v) for k, v in encoding.items()}
        item["labels"] = torch.tensor(aligned_labels, dtype=torch.long)
        return item


def sample_stratified(data, max_samples):
    """
    Stratified sampling for LLM evaluation subset.
    Preserves email/PER/no-entity proportions from full set.
    """
    has_email    = [e for e in data if "B-EMAIL" in e["ner_tags"]]
    has_per_only = [e for e in data if "B-PER"   in e["ner_tags"]
                    and "B-EMAIL" not in e["ner_tags"]]
    no_entities  = [e for e in data if "B-PER"   not in e["ner_tags"]
                    and "B-EMAIL" not in e["ner_tags"]]

    ratio   = max_samples / len(data)
    n_email = max(1, int(len(has_email)    * ratio)) if has_email    else 0
    n_per   = max(1, int(len(has_per_only) * ratio)) if has_per_only else 0
    n_none  = max(1, int(len(no_entities)  * ratio)) if no_entities  else 0

    random.shuffle(has_email)
    random.shuffle(has_per_only)
    random.shuffle(no_entities)

    subset = has_email[:n_email] + has_per_only[:n_per] + no_entities[:n_none]
    random.shuffle(subset)

    print(f"\n--- Subset ({len(subset)}/{len(data)} samples) ---")
    print(f"  With email  : {sum(1 for e in subset if 'B-EMAIL' in e['ner_tags'])}")
    print(f"  With PER    : {sum(1 for e in subset if 'B-PER'   in e['ner_tags'])}")
    print(f"  No entities : {sum(1 for e in subset if 'B-PER' not in e['ner_tags'] and 'B-EMAIL' not in e['ner_tags'])}")
    return subset
