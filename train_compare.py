"""Fine-tune one transformer model for travel destination recommendation and record accuracy per run.

Sample script, written with AI assistance in November 2026. No results have been produced with it.
Steps: preprocessing -> tokenisation -> fine-tuning -> accuracy + confusion matrix.

Input CSV columns: text, label
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

MODELS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "t5": "t5-base",
    "gpt": "gpt2",
    "llama": "meta-llama/Llama-3.2-1B",
}


def clean_text(text: str) -> str:
    """Text cleaning, noise removal and normalisation."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"<[^>]+>", " ", text)                     # HTML tags
    text = re.sub(r"[^a-z0-9\s.,!?']", " ", text)            # symbols / emojis
    return re.sub(r"\s+", " ", text).strip()


class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings, self.labels = encodings, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def run_once(df, model_name, seed, max_len, epochs, batch):
    set_seed(seed)
    labels = sorted(df["label"].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    y = df["label"].map(lab2id).values
    x_tr, x_te, y_tr, y_te = train_test_split(df["text"].values, y, test_size=0.2,
                                              random_state=seed, stratify=y)

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:                                 # GPT / LLaMA have no pad token
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))
    model.config.pad_token_id = tok.pad_token_id

    enc = lambda x: tok(list(x), truncation=True, padding="max_length", max_length=max_len)
    train_ds, test_ds = ReviewDataset(enc(x_tr), y_tr), ReviewDataset(enc(x_te), y_te)

    args = TrainingArguments(output_dir="tmp_trainer", num_train_epochs=epochs,
                             per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
                             learning_rate=2e-5, weight_decay=0.01, seed=seed,
                             save_strategy="no", report_to=[], logging_steps=50)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()
    logits = trainer.predict(test_ds).predictions
    if isinstance(logits, tuple):                             # T5 returns (logits, encoder states)
        logits = logits[0]
    pred = np.argmax(logits, axis=-1)
    return accuracy_score(y_te, pred), confusion_matrix(y_te, pred), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--hf-model", help="override the Hugging Face checkpoint")
    ap.add_argument("--runs", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.data).dropna(subset=["text", "label"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    name = a.hf_model or MODELS[a.model]

    rows = []
    for r in range(a.runs):
        acc, cm, labels = run_once(df, name, seed=42 + r, max_len=a.max_len, epochs=a.epochs, batch=a.batch)
        rows.append({"run": r + 1, "seed": 42 + r, "accuracy": acc})
        print(f"{a.model} run {r + 1}/{a.runs}: accuracy = {acc:.4f}")
        if r == 0:
            pd.DataFrame(cm, index=labels, columns=labels).to_csv(f"{a.out}/{a.model}_confusion_matrix.csv")
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}/{a.model}_runs.csv", index=False)
    print(f"{a.model}: mean accuracy {res.accuracy.mean():.4f} (sd {res.accuracy.std():.4f}, n = {len(res)})")


if __name__ == "__main__":
    main()
