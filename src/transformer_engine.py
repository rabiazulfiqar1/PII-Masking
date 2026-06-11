"""
src/encoder.py — Training and evaluation for encoder-based NER models.
Handles both BERT and DeBERTa through config-driven differences:
  - DeBERTa uses eps=1e-6 in AdamW (stability)
  - DeBERTa removes token_type_ids (not supported)
  - Both use weighted cross-entropy loss
  - Both use linear warmup scheduler
"""

import os
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
    pipeline,
)

from config.config import LABEL2ID, ID2LABEL, RAW_WEIGHTS, ENCODER_CONFIG
from src.data_preprocessing import PII_NER_Dataset, split_train_val, get_augmented_train
from src.performance_metrics import compute_metrics, print_metrics


def build_loss_fn(device):
    """
    Inverse-frequency weighted cross-entropy loss.

    Why: Dataset has 91:1 O:B-EMAIL imbalance.
    Weighting forces the model to penalize missing
    rare entities (B-EMAIL, B-PER) more than O.

    Weights are normalized so mean ≈ 1.0 (stable training).
    I-EMAIL gets weight=1.0 since it has 0 training samples.
    """
    raw  = torch.tensor(RAW_WEIGHTS, dtype=torch.float)
    mean = raw[:4].mean()           # exclude I-EMAIL (as it has 0 samples)
    norm = raw / mean

    print("Class weights:")
    for label, w in zip(["O", "B-PER", "I-PER", "B-EMAIL", "I-EMAIL"], norm):
        print(f"  {label:<10}: {w:.4f}")

    return nn.CrossEntropyLoss(weight=norm.to(device), ignore_index=-100)


def train_encoder(model_key, raw_train, save_path):
    """
    Train an encoder model (bert or deberta) from config.

    Args:
        model_key  : "bert" or "deberta"
        raw_train  : raw (non-augmented) training data
        save_path  : directory to save best checkpoint

    DeBERTa-specific handling:
        - eps=1e-6 in AdamW (default 1e-8 causes instability)
        - token_type_ids removed from batch
    """
    cfg        = ENCODER_CONFIG[model_key]
    model_name = cfg["model_name"]
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    aug_train = get_augmented_train(raw_train)

    train_data, val_data = split_train_val(aug_train, val_ratio=0.15)

    train_dataset = PII_NER_Dataset(train_data, tokenizer, LABEL2ID, cfg["max_length"])
    val_dataset   = PII_NER_Dataset(val_data,   tokenizer, LABEL2ID, cfg["max_length"])

    collator = DataCollatorForTokenClassification(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                              shuffle=True,  collate_fn=collator)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg["batch_size"],
                              shuffle=False, collate_fn=collator)

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    optimizer_kwargs = dict(
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    if model_key == "deberta":
        optimizer_kwargs["eps"] = cfg.get("eps", 1e-6)

    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)

    # Loss — use weighted CE for BERT, normal CE for DeBERTa
    use_weighted = cfg.get("weighted_loss", True)
    if use_weighted:
        loss_fct = build_loss_fn(device)
    else:
        print("  Using standard (unweighted) CrossEntropyLoss")
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    total_steps = len(train_loader) * cfg["max_epochs"]
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(cfg["warmup_ratio"] * total_steps),
        num_training_steps=total_steps,
    )

    best_f1, patience = 0.0, 0

    for epoch in range(cfg["max_epochs"]):
        model.train()
        total_loss, valid_steps = 0.0, 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['max_epochs']}"):
            batch  = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")

            batch.pop("token_type_ids", None)

            outputs = model(**batch)
            loss    = loss_fct(
                outputs.logits.view(-1, len(LABEL2ID)),
                labels.view(-1)
            )

            # Nan/Inf loss was observed during training (especially with DeBERTa).
            if torch.isnan(loss) or torch.isinf(loss):
                print("Skipping NaN/Inf batch")
                continue

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"])
            optimizer.step()
            scheduler.step()

            total_loss  += loss.item()
            valid_steps += 1

        avg_loss = total_loss / valid_steps if valid_steps > 0 else float("nan")
        print(f"\nEpoch {epoch+1} - Loss: {avg_loss:.4f} ({valid_steps}/{len(train_loader)} steps)")

        metrics = evaluate_encoder(model, val_loader, device)
        print_metrics(metrics, split="Validation")

        if metrics["overall_f1"] > best_f1:
            best_f1 = metrics["overall_f1"]
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            patience = 0
            print(f"  → Best model saved (F1: {best_f1:.4f})")
        else:
            patience += 1
            print(f"  → No improvement. Patience: {patience}/{cfg['patience']}")
            if patience >= cfg["patience"]:
                print(f"  → Early stopping at epoch {epoch+1}")
                break

    print(f"\nTraining complete. Best Val F1: {best_f1:.4f}")
    return tokenizer

def evaluate_encoder(model, dataloader, device, id2label=ID2LABEL):
    """
    Run model on dataloader and return metrics dict.
    Skips -100 (padding/subword) tokens in evaluation.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            batch  = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            batch.pop("token_type_ids", None)  # DeBERTa does not use token_type_ids
            outputs = model(**batch)
            preds   = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            labels  = labels.cpu().numpy()
            for pred_seq, label_seq in zip(preds, labels):
                all_preds.append( [id2label[p_i] for p_i, l_i in zip(pred_seq, label_seq) if l_i != -100])
                all_labels.append([id2label[l_i] for p_i, l_i in zip(pred_seq, label_seq) if l_i != -100])

    return compute_metrics(all_labels, all_preds)


def evaluate_on_test(model_path, raw_test, augmented_test, model_key="bert"):
    """
    Two-tier test evaluation:
      1. Official test set  — names only (no emails injected)
      2. Augmented test set — names + emails (seed=99)

    Reports separate metrics for each to isolate email detection performance.
    """
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg       = ENCODER_CONFIG[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForTokenClassification.from_pretrained(model_path).to(device)
    print(f"  Loaded model from: {model_path}")

    collator = DataCollatorForTokenClassification(tokenizer)

    def _eval(data, label):
        dataset = PII_NER_Dataset(data, tokenizer, LABEL2ID, cfg["max_length"])
        loader  = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collator)
        metrics = evaluate_encoder(model, loader, device)
        print_metrics(metrics, split=label)
        return metrics

    print(f"\n{'='*52}")
    print("  Evaluation 1 — Official Test Set (Names Only)")
    print(f"{'='*52}")
    official_metrics = _eval(raw_test, "Official Test")

    print(f"\n{'='*52}")
    print("  Evaluation 2 — Augmented Test Set (Names + Emails)")
    print(f"{'='*52}")
    augmented_metrics = _eval(augmented_test, "Augmented Test")

    return official_metrics, augmented_metrics

def load_encoder_pipeline(model_path, device=None):
    """Load a trained encoder as HuggingFace NER pipeline."""
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
        
    
    return pipeline(
        "ner",
        model=model_path,
        tokenizer=model_path,
        aggregation_strategy="simple",
        device=device,
    )


def mask_with_encoder(ner_pipe, text):
    """
    Mask PII entities detected by encoder pipeline.

    Steps:
      1. Run NER pipeline → character-level spans
      2. Walk forward for EMAIL entities to fix subword truncation
         (BERT WordPiece sometimes cuts .com from john@gmail.com)
      3. Merge overlapping/adjacent spans
      4. Replace spans with [REDACTED] in reverse order
         (reverse preserves earlier string indices)
    """
    entities  = ner_pipe(text)
    intervals = []

    for ent in entities:
        if ent["entity_group"] in ("PER", "EMAIL"):
            start, end = ent["start"], ent["end"]

            # Extend end to cover full token (fixes .com truncation)
            # encoder sometimes stops mid-word due to subword splitting
            # Walk forward until space or end of string
            if ent["entity_group"] == "EMAIL":
                while end < len(text) and text[end] not in (' ', '\t', '\n', ','):
                    end += 1

            intervals.append((start, end, ent["entity_group"]))

    if not intervals:
        return text

    # Merge contiguous or overlapping intervals
    intervals.sort(key=lambda x: x[0])
    # Only merge intervals of the SAME type that are truly overlapping (avoids NAME+EMAIL fusion)
    merged = [list(intervals[0])]
    for start, end, etype in intervals[1:]:
        prev = merged[-1]
        if etype == prev[2] and start <= prev[1]:   # same type AND overlapping
            prev[1] = max(prev[1], end)
        else:
            merged.append([start, end, etype])      # different type → new interval

    # Replace in reverse order to preserve indices
    merged.sort(key=lambda x: x[0], reverse=True)
    masked_text = text
    for start, end, _ in merged:
        if start < end and text[start] == ' ':
            start += 1
        if start < end and end <= len(text) and text[end-1] == ' ':
            end -= 1
        if start < end:
            masked_text = masked_text[:start] + "[REDACTED]" + masked_text[end:]

    return masked_text