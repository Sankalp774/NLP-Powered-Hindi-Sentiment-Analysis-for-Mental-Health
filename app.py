"""
Hindi sentiment analysis for mental-health style feedback (demo).

Classic ML baseline: TF-IDF + Multinomial Naive Bayes + Gradio UI.
Not a clinical tool — educational / portfolio project only.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = Path(__file__).resolve().parent / "sen_1k.csv"

STRESS_TIPS_HI = {
    "yoga": "योग के आसन जैसे शवासन, अनुलोम-विलोम और बालासन तनाव कम करने में मदद करते हैं।",
    "meditation": "दिन में 10-15 मिनट ध्यान करने से मन को शांति और स्थिरता मिलती है।",
    "breathing": "गहरी सांस लेने की तकनीकें जैसे प्राणायाम मन को शांत करती हैं।",
    "physical_activity": "नियमित व्यायाम जैसे पैदल चलना या हल्का व्यायाम तनाव को दूर करता है।",
    "hobbies": "अपने पसंदीदा शौक जैसे चित्रकारी, संगीत सुनना, या बागवानी में समय बिताएं।",
}


def clean_text(text: str) -> str:
    """Keep Devanagari characters and spaces."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^\u0900-\u097F\s]", "", text)


def load_and_train():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns.")

    df = df.dropna(subset=["text", "label"]).copy()
    df["cleaned_text"] = df["text"].astype(str).map(clean_text)

    vectorizer = TfidfVectorizer(max_features=5000)
    x = vectorizer.fit_transform(df["cleaned_text"])
    y = df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    model = MultinomialNB()
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    print("=== Hold-out evaluation (20% test) ===")
    print(f"Accuracy: {acc:.4f}")
    print(report)

    return model, vectorizer, acc


MODEL, VECTORIZER, HOLD_OUT_ACC = load_and_train()


def predict_sentiment(user_input: str) -> str:
    cleaned = clean_text(user_input or "")
    if not cleaned.strip():
        return "कृपया हिंदी में कुछ लिखें। / Please enter Hindi text."

    vec = VECTORIZER.transform([cleaned])
    prediction = MODEL.predict(vec)[0]
    label = str(prediction)

    if label.lower() in {"positive", "pos"}:
        return "भावना: सकारात्मक (Positive)\nव्यक्ति अपेक्षाकृत तनाव-मुक्त लगता है।"
    if label.lower() in {"negative", "neg"}:
        tips = "\n".join(f"• {t}" for t in STRESS_TIPS_HI.values())
        return (
            "भावना: नकारात्मक (Negative)\n"
            "यह एक डेमो सुझाव है — चिकित्सा सलाह नहीं।\n\n"
            f"तनाव कम करने के सामान्य सुझाव:\n{tips}"
        )
    return f"भावना: {label} (Neutral / other)\nकोई तीव्र भावना स्पष्ट नहीं।"


def build_ui() -> gr.Interface:
    return gr.Interface(
        fn=predict_sentiment,
        inputs=gr.Textbox(
            label="हिंदी पाठ",
            placeholder="उदाहरण: मुझे आज बहुत चिंता हो रही है।",
            lines=3,
        ),
        outputs=gr.Textbox(label="परिणाम", lines=10),
        title="Hindi Sentiment Analysis (Mental Wellness Demo)",
        description=(
            f"TF-IDF + MultinomialNB baseline on ~1k Hindi samples. "
            f"Hold-out accuracy ≈ **{HOLD_OUT_ACC:.1%}**. "
            "Educational only — not a clinical diagnostic tool."
        ),
        examples=[
            ["मैं आज बहुत खुश हूं।"],
            ["मुझे चिंता महसूस हो रही है।"],
            ["आज का दिन सामान्य रहा।"],
        ],
    )


if __name__ == "__main__":
    build_ui().launch()
