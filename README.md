# Hindi Sentiment Analysis — Mental Wellness Demo

**Classical NLP/ML benchmark suite** for Hindi sentiment with a Gradio demo and optional transformer fine-tune.

```text
raw Hindi CSV
  → Devanagari cleaning
  → TF-IDF (1–2 grams)
  → MultinomialNB | LogisticRegression | LinearSVC
  → 5-fold CV + hold-out metrics → metrics/eval_report.json
  → best model artifact → Gradio UI
  → optional: Hindi BERT fine-tune (--with-transformer)
```

> Educational demo only. **Not** a clinical or diagnostic product.

## Interview signals

| Signal | Implementation |
|--------|----------------|
| Multiple baselines, not one model | MNB, LogReg, LinearSVC |
| Proper validation | Stratified 5-fold CV + hold-out |
| Macro-F1 + confusion matrix | `metrics/eval_report.json` |
| Reproducible artifact | `artifacts/best_classical.joblib` |
| Optional deep model | `l3cube-pune/hindi-bert-v2` fine-tune |
| Honest scope | wellness tips are static templates |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train + evaluate (writes metrics + best model)
python -m src.train_eval

# UI
python app.py

# Optional transformer baseline (install torch/transformers/datasets first)
python -m src.train_eval --with-transformer
```

## Dataset

| File | Role |
|------|------|
| `sen_1k.csv` | ~1k labeled Hindi samples (`text`, `label`) |

## Layout

```text
src/preprocess.py
src/train_eval.py      # training + CV + metrics
app.py                 # Gradio inference
artifacts/             # best_classical.joblib (generated)
metrics/               # eval_report.json (generated)
```

## Measured results (regenerate with `python -m src.train_eval`)

Hold-out **20%** + stratified **5-fold CV** on `sen_1k.csv`:

| Model | Hold-out Acc | Hold-out Macro-F1 | CV Macro-F1 (mean±std) |
|-------|-------------:|------------------:|------------------------|
| TF-IDF + MultinomialNB | *(see JSON)* | *(see JSON)* | *(see JSON)* |
| TF-IDF + LogReg | *(see JSON)* | *(see JSON)* | *(see JSON)* |
| **TF-IDF + LinearSVC (best)** | **0.78** | **0.77** | **0.75 ± 0.03** |

Full confusion matrices and per-class P/R/F1: [`metrics/eval_report.json`](metrics/eval_report.json).

## Limitations

- Small dataset → limited domain transfer  
- Tips are not personalized therapy  
- Transformer path needs GPU/time for strong results  

## Author

Sankalp Sahu
