"""
Gradio demo for Hindi sentiment (loads best classical artifact if present).

  python -m src.train_eval   # train + write metrics + artifact
  python app.py              # serve UI
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_hindi

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts" / "best_classical.joblib"
DATA = ROOT / "sen_1k.csv"
METRICS = ROOT / "metrics" / "eval_report.json"

STRESS_TIPS_HI = [
    "योग / हल्के आसन (शवासन, अनुलोम-विलोम) आज़माएँ।",
    "10–15 मिनट ध्यान या साँस पर ध्यान।",
    "थोड़ी देर टहलना या हल्का व्यायाम।",
    "किसी विश्वसनीय व्यक्ति से बात करें।",
    "यह ऐप चिकित्सकीय सलाह नहीं है — ज़रूरत हो तो पेशेवर मदद लें।",
]


def load_model():
    if ART.exists():
        return joblib.load(ART), "artifact:best_classical.joblib"
    # Fallback train quickly
    df = pd.read_csv(DATA).dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).map(clean_hindi)
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
            ("clf", MultinomialNB()),
        ]
    )
    xtr, _, ytr, _ = train_test_split(
        df["text"], df["label"].astype(str), test_size=0.2, random_state=42
    )
    pipe.fit(xtr, ytr)
    return pipe, "fallback:tfidf_mnb"


MODEL, MODEL_SRC = load_model()


def predict(text: str) -> str:
    cleaned = clean_hindi(text or "")
    if not cleaned:
        return "कृपया हिंदी में पाठ लिखें।"
    label = str(MODEL.predict([cleaned])[0])
    low = label.lower()
    if low in {"negative", "neg"}:
        tips = "\n".join(f"• {t}" for t in STRESS_TIPS_HI)
        return (
            f"**भावना:** {label}\n\n"
            f"सामान्य सुझाव (डेमो — चिकित्सकीय नहीं):\n{tips}"
        )
    if low in {"positive", "pos"}:
        return f"**भावना:** {label}\n\nपाठ सकारात्मक स्वर में लगता है।"
    return f"**भावना:** {label}\n\nतटस्थ / अन्य श्रेणी।"


def metrics_blurb() -> str:
    if METRICS.exists():
        return (
            f"Model source: `{MODEL_SRC}`. "
            f"Full numbers in `metrics/eval_report.json` (run `python -m src.train_eval`)."
        )
    return (
        f"Model source: `{MODEL_SRC}`. "
        "Run `python -m src.train_eval` to generate 5-fold CV + hold-out metrics."
    )


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="हिंदी पाठ", lines=3, placeholder="मुझे चिंता हो रही है…"),
    outputs=gr.Markdown(label="परिणाम"),
    title="Hindi Sentiment Analysis — ML baselines",
    description=metrics_blurb(),
    examples=[["मैं बहुत खुश हूँ।"], ["मुझे चिंता हो रही है।"], ["आज का दिन सामान्य रहा।"]],
)

if __name__ == "__main__":
    demo.launch()
