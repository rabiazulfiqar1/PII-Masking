"""
src/metrics.py — Shared evaluation metrics for encoder and LLM models.
Computes accuracy, precision, recall, F1, FNR, FPR at token level
for global, PER, and EMAIL entity types.
"""
from seqeval.metrics import precision_score, recall_score, f1_score


def compute_metrics(all_labels, all_preds):
    """
    Compute full metric suite from lists of BIO tag sequences.

    Args:
        all_labels : list of lists — ground truth BIO tag sequences
        all_preds  : list of lists — predicted BIO tag sequences

    Returns:
        dict with accuracy, fpr, overall_*/name_*/email_* metrics
    """
    flat_preds  = [t for seq in all_preds  for t in seq]
    flat_labels = [t for seq in all_labels for t in seq]
    total       = len(flat_labels)

    # Global token-level
    correct = sum(1 for p, gt in zip(flat_preds, flat_labels) if p == gt)
    g_fp    = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt == "O" and p != "O")
    g_tn    = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt == "O" and p == "O")

    def _entity_metrics(b_tag, i_tag=None):
        true_tags = {b_tag, i_tag} if i_tag else {b_tag}
        tp = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt in true_tags     and p in true_tags)
        fp = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt not in true_tags  and p in true_tags)
        fn = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt in true_tags      and p not in true_tags)
        tn = sum(1 for p, gt in zip(flat_preds, flat_labels) if gt not in true_tags  and p not in true_tags)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        fnr  = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "fnr": fnr, "fpr": fpr}

    name_m  = _entity_metrics("B-PER",   "I-PER")
    email_m = _entity_metrics("B-EMAIL", "I-EMAIL")

    overall_prec = precision_score(all_labels, all_preds)
    overall_rec  = recall_score(all_labels, all_preds)
    overall_f1   = f1_score(all_labels, all_preds)

    return {
        "accuracy":          correct / total if total > 0 else 0.0,
        "fpr":               g_fp / (g_fp + g_tn) if (g_fp + g_tn) > 0 else 0.0,
        "overall_precision": overall_prec,
        "overall_recall":    overall_rec,
        "overall_f1":        overall_f1,
        "overall_fnr":       1 - overall_rec,
        "name_precision":    name_m["precision"],
        "name_recall":       name_m["recall"],
        "name_f1":           name_m["f1"],
        "name_fnr":          name_m["fnr"],
        "name_fpr":          name_m["fpr"],
        "email_precision":   email_m["precision"],
        "email_recall":      email_m["recall"],
        "email_f1":          email_m["f1"],
        "email_fnr":         email_m["fnr"],
        "email_fpr":         email_m["fpr"],
    }


def print_metrics(metrics, split="Results"):
    print(f"\n{'='*52}")
    print(f"  {split}")
    print(f"{'='*52}")
    print("  Global:")
    print(f"    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    Precision : {metrics['overall_precision']:.4f}")
    print(f"    Recall    : {metrics['overall_recall']:.4f}")
    print(f"    F1        : {metrics['overall_f1']:.4f}")
    print(f"    FNR       : {metrics['overall_fnr']:.4f}")
    print(f"    FPR       : {metrics['fpr']:.4f}")
    print("\n  Name Masking (PER):")
    print(f"    Precision : {metrics['name_precision']:.4f}")
    print(f"    Recall    : {metrics['name_recall']:.4f}")
    print(f"    F1        : {metrics['name_f1']:.4f}")
    print(f"    FNR       : {metrics['name_fnr']:.4f}")
    print(f"    FPR       : {metrics['name_fpr']:.4f}")
    print("\n  Email Masking:")
    print(f"    Precision : {metrics['email_precision']:.4f}")
    print(f"    Recall    : {metrics['email_recall']:.4f}")
    print(f"    F1        : {metrics['email_f1']:.4f}")
    print(f"    FNR       : {metrics['email_fnr']:.4f}")
    print(f"    FPR       : {metrics['email_fpr']:.4f}")
    print(f"{'='*52}\n")


def print_comparison_table(all_results):
    """
    Print side-by-side comparison table for all models.
    all_results = dict of {model_label: metrics_dict}
    """
    metrics_to_show = [
        ("overall_f1",        "Overall F1  "),
        ("overall_fnr",       "Overall FNR "),
        ("fpr",               "Overall FPR "),
        ("name_f1",           "Name F1     "),
        ("name_fnr",          "Name FNR    "),
        ("name_fpr",          "Name FPR    "),
        ("email_f1",          "Email F1    "),
        ("email_fnr",         "Email FNR   "),
        ("email_fpr",         "Email FPR   "),
    ]
    labels = list(all_results.keys())
    col_w  = 14

    width  = 16 + col_w * len(labels) + 4
    print("\n" + "=" * width)
    print("  FINAL COMPARISON TABLE")
    print("=" * width)
    header = f"  {'Metric':<16}" + "".join(f"{col:>{col_w}}" for col in labels)
    print(header)
    print("  " + "-" * (width - 2))
    for key, label in metrics_to_show:
        row = f"  {label:<16}"
        for col in labels:
            val = all_results[col].get(key, float("nan"))
            row += f"{val:>{col_w}.4f}"
        print(row)
    print("=" * width + "\n")
