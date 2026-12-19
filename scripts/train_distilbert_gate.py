"""Optional DistilBERT fine-tuning script for the ChronoMem temporal gate classifier.

Requires optional Hugging Face + PyTorch extras:
    uv pip install -e ".[ml,ml-hf]"

Uses the exact same disjoint train/val splits (`data/classifier_train.jsonl`,
`data/classifier_val.jsonl`) while keeping `data/eval_100.jsonl` completely frozen.
"""

from __future__ import annotations

import json
from pathlib import Path

TRAIN_PATH = Path("data/classifier_train.jsonl")
VAL_PATH = Path("data/classifier_val.jsonl")
OUT_DIR = Path("models/gate_distilbert")


def _load(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    try:
        import numpy as np
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise ImportError(
            'DistilBERT trainer requires optional extras: uv pip install -e ".[ml,ml-hf]"'
        ) from exc

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok(batch: dict[str, list]) -> dict[str, list]:
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=96)

    train_ds = Dataset.from_list(_load(TRAIN_PATH)).map(tok, batched=True)
    val_ds = Dataset.from_list(_load(VAL_PATH)).map(tok, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def compute_metrics(eval_pred: tuple) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
        }

    args = TrainingArguments(
        output_dir=str(OUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("DistilBERT eval metrics:", metrics)


if __name__ == "__main__":
    main()
