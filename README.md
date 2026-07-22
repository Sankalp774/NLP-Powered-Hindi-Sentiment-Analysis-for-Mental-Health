# Hindi Sentiment Analysis (Mental Wellness Demo)

Classic **NLP / ML baseline** for Hindi text:

- Clean Devanagari text  
- **TF-IDF** features  
- **Multinomial Naive Bayes** classifier  
- **Gradio** UI with stress-reduction tips when sentiment is negative  

> Educational demo only. **Not** a medical or clinical product.

## Why this project exists

Shows I can ship a complete **data → train → evaluate → UI** loop for an Indian-language NLP task — important for applied ML fresher roles.

## Dataset

| File | Description |
|------|-------------|
| `sen_1k.csv` | ~1k labeled Hindi samples (`text`, `label`) |

Labels are treated as Positive / Negative / Neutral (or dataset-native labels).

## Results

On startup the app prints a **20% hold-out** evaluation:

- Accuracy (see console after `python app.py`)
- Full `classification_report` (precision / recall / F1 per class)

*Numbers depend on the CSV split; re-run locally to reproduce.*

## Stack

- Python, pandas  
- scikit-learn (TF-IDF + MultinomialNB)  
- Gradio  

## Setup & run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the Gradio URL and try the Hindi examples.

## Layout

```text
app.py              # train + evaluate + Gradio
sen_1k.csv          # dataset
requirements.txt
README.md
```

Legacy entrypoint `sentiment_analysis.py` is removed in favor of `app.py`.

## Limitations

- Small dataset → limited generalization  
- No deep learning / transformer baseline in this repo  
- Stress tips are static templates, not personalized clinical advice  
- Hindi preprocessing is character-filter only (no morphology)

## Author

Sankalp Sahu — portfolio project.

## License

MIT / educational use.
