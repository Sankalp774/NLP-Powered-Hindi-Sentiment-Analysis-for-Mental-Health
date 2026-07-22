"""
Train + evaluate classical and optional transformer baselines for Hindi sentiment.

Usage:
  python -m src.train_eval
  python -m src.train_eval --with-transformer   # heavier; needs torch+transformers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import clean_hindi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sen_1k.csv"
METRICS = ROOT / "metrics"
MODELS = ROOT / "artifacts"


def load_df() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).map(clean_hindi)
    df = df[df["text"].str.len() > 0]
    return df


def classical_baselines(df: pd.DataFrame) -> dict:
    x = df["text"].values
    y = df["label"].astype(str).values
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "tfidf_mnb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
                ("clf", MultinomialNB()),
            ]
        ),
        "tfidf_logreg": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "tfidf_linearsvc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
                ("clf", LinearSVC(class_weight="balanced")),
            ]
        ),
    }

    report: dict = {"models": {}, "best_model": None}
    best_f1 = -1.0
    best_name = ""
    best_pipe = None
    best_split = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, preds).tolist()
        cls_report = classification_report(y_test, preds, zero_division=0, output_dict=True)

        report["models"][name] = {
            "holdout_accuracy": round(acc, 4),
            "holdout_macro_f1": round(f1, 4),
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_scores)), 4),
            "confusion_matrix": cm,
            "classification_report": cls_report,
        }
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe
            best_split = (x_test, y_test, preds)

    report["best_model"] = best_name
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODELS / "best_classical.joblib")

    # Save human-readable CM
    if best_split:
        labels = sorted(set(y_train) | set(y_test))
        report["label_order_note"] = (
            "confusion_matrix rows/cols follow sklearn default label order "
            f"for that model; labels seen: {labels}"
        )

    return report


def optional_transformer(df: pd.DataFrame) -> dict:
    """Lightweight few-epoch fine-tune if transformers/torch available."""
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split
    except ImportError as e:
        return {"skipped": True, "reason": f"missing deps: {e}"}

    model_name = "l3cube-pune/hindi-bert-v2"
    le = LabelEncoder()
    df = df.copy()
    df["label_id"] = le.fit_transform(df["label"].astype(str))
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label_id"]
    )

    tok = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, padding="max_length", max_length=128)

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]]).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df[["text", "label_id"]]).map(tokenize, batched=True)
    train_ds = train_ds.rename_column("label_id", "labels")
    test_ds = test_ds.rename_column("label_id", "labels")
    cols = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=cols)
    test_ds.set_format(type="torch", columns=cols)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(le.classes_)
    )
    args = TrainingArguments(
        output_dir=str(MODELS / "hindi-bert-runs"),
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1,
        learning_rate=2e-5,
        evaluation_strategy="no",
        save_strategy="no",
        logging_steps=50,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()
    preds = trainer.predict(test_ds)
    y_true = test_df["label_id"].values
    y_pred = preds.predictions.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "skipped": False,
        "model": model_name,
        "holdout_accuracy": round(acc, 4),
        "holdout_macro_f1": round(f1, 4),
        "labels": list(le.classes_),
        "note": "1-epoch demo fine-tune; increase epochs for stronger results.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-transformer", action="store_true")
    args = parser.parse_args()

    df = load_df()
    report = {
        "dataset_rows": int(len(df)),
        "label_counts": df["label"].astype(str).value_counts().to_dict(),
        "classical": classical_baselines(df),
    }
    if args.with_transformer:
        report["transformer"] = optional_transformer(df)
    else:
        report["transformer"] = {
            "skipped": True,
            "reason": "pass --with-transformer to run Hindi BERT fine-tune",
        }

    METRICS.mkdir(parents=True, exist_ok=True)
    out = METRICS / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False)[:4000])
    print(f"\nWrote {out}")
    print(f"Best classical model artifact: {MODELS / 'best_classical.joblib'}")


if __name__ == "__main__":
    main()
