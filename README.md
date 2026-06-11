# PII Masking — NER Fine-Tuning Pipeline

End-to-end text redaction project for detecting and masking **names** and **email addresses** using fine-tuned encoder models (BERT, DeBERTa) and zero-shot LLM prompting (Qwen2.5-1.5B-Instruct).

This repository includes data preprocessing, model training, evaluation, comparison reports, and a simple inference demo.

## Overview

This project compares two distinct architectures for PII redaction:

- **Fine-Tuned Encoders:** BERT-base-cased and DeBERTa-v3-small trained with Inverse-Frequency Weighted Loss to handle extreme class imbalance.

- **Zero-Shot LLMs:** Qwen2.5-1.5B-Instruct evaluated for rapid-prototyping viability and format sensitivity.


## Project Structure

```
PII Masking/
├── main.py                          ← single entry point (full pipeline)
├── config.py                        ← central configuration (paths, hyperparameters)
├── train_transformer.py             ← standalone encoder training script
├── evaluate_models.py               ← standalone evaluation script
├── run_llm_inference.py             ← standalone LLM inference script
├── inference.py                     ← interactive PII masking demo
├── requirements.txt
├── data/
│   ├── raw/                         ← place data.json and test_data.json here
│   └── processed/                   ← augmented data (auto-generated)
├── models/                          ← saved model checkpoints
├── results/
│   ├── all_results.json             ← combined comparison results
│   ├── bert_results.json            ← BERT per-model results
│   ├── deberta_results.json         ← DeBERTa per-model results
│   ├── comparison.csv               ← combined comparison table
│   ├── comparison.png               ← combined comparison plot
│   ├── llm_predictions/             ← LLM prediction outputs
│   └── transformer_logs/
└── src/
    ├── data_preprocessing.py        ← loading, email injection, splitting, Dataset
    ├── transformer_engine.py        ← encoder training & evaluation loop
    ├── llm_handler.py               ← LLM prompting, parsing, batched inference
    └── performance_metrics.py       ← metrics computation & comparison table
```

## Setup

```bash
pip install -r requirements.txt
```

Place the provided datasets in `data/raw/`:
```
data/raw/data.json
data/raw/test_data.json
```

## Run

```bash
python main.py                  # full pipeline: data prep → train → eval → demo
python main.py --skip_train     # use saved models, skip training
python main.py --eval_only      # evaluation + demo only
python main.py --demo_only      # inference demo only
python main.py --model bert     # train BERT only
python main.py --model deberta  # train DeBERTa only
python main.py --skip_llm       # skip LLM evaluation
```

The full pipeline:
1. **Data Preparation** — Load WikiNeural data, EDA, inject synthetic emails (25% of PER entries)
2. **Training** — Fine-tune BERT and DeBERTa on augmented data with stratified train/val split
3. **Evaluation** — Evaluate on official test (names only) + augmented test (names + emails), print comparison table
4. **Inference Demo** — Mask PII on sample sentences

## Configuration

All hyperparameters are in `config.py`:

| Model   | LR    | Epochs | Patience | Loss     | Notes                    |
|---------|-------|--------|----------|----------|--------------------------|
| BERT    | 2e-5  | 5      | 2        | Weighted | Inverse-frequency weights |
| DeBERTa | 1e-5  | 5      | 2        | Normal   | eps=1e-6 for stability    |

## Results

| Metric       | BERT (Aug) | DeBERTa (Aug) | Qwen-ZeroShot (Aug) |
|-------------|-----------|--------------|---------------------|
| Overall F1  | 0.9846    | 0.9413       | 0.7234              |
| Name F1     | 0.9905    | 0.9622       | 0.8616              |
| Email F1    | 0.9978    | 0.9978       | 0.0000              |
| Overall FNR | 0.0098    | 0.0395       | 0.3706              |
| Overall FPR | 0.0016    | 0.0061       | 0.0091              |

Detailed results are stored in `results/all_results.json`.

## Custom Demo Sentences

You can modify the demo sentences in `config.py` to test the model on your own sentences.

## Models

Trained models are saved to `models/bert_pii_model/` and `models/deberta_pii_model/`.
Regenerate by running `python main.py`.