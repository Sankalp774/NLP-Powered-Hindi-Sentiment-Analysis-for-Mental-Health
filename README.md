# Hindi Sentiment Analysis — Mental Wellness Demo

![NLP-Powered-Hindi-Sentiment-Analysis-for-Mental-Health project poster](docs/artwork/project-poster.png)

> **Created:** (2024-11-17)  
> **Latest update:** (2026-07-22) — Multi-baseline ML (TF-IDF+LinearSVC) + 5-fold CV metrics + Gradio app

## About

Educational Hindi sentiment classifier with a Gradio UI and optional stress-reduction tips when sentiment is negative.

> **Not** a clinical product.

## What I learned

| Topic | How this project taught it |
|-------|----------------------------|
| NLP preprocessing | Devanagari cleaning, tokenization via vectorizers |
| Feature extraction | TF-IDF (1–2 grams) |
| Classical ML | MultinomialNB, Logistic Regression, LinearSVC |
| Evaluation | Hold-out accuracy, macro-F1, confusion matrix, CV |
| ML packaging | `joblib` artifact + metrics JSON |
| Productizing ML | Gradio inference UI |

## Measured results (`python -m src.train_eval`)

| Model | Hold-out Acc | Hold-out Macro-F1 | CV Macro-F1 |
|-------|-------------:|------------------:|------------:|
| TF-IDF + MultinomialNB | 0.69 | 0.58 | ~0.55 |
| TF-IDF + LogReg | 0.75 | 0.74 | ~0.73 |
| **TF-IDF + LinearSVC (best)** | **0.78** | **0.77** | **0.75 ± 0.03** |

Full report: [`metrics/eval_report.json`](metrics/eval_report.json).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train_eval
python app.py
```

## Layout

```text
src/preprocess.py
src/train_eval.py
app.py
sen_1k.csv
artifacts/   # best_classical.joblib
metrics/     # eval_report.json
```

## Limitations

Small dataset; tips are static; not medical advice.

## Author

Sankalp Sahu
