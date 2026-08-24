# 🎬 IMDB Sentiment Classifier

A simple web app that predicts whether a movie review is **Positive** or **Negative**, built with a classic NLP pipeline (TF-IDF + a scikit-learn classifier) and served through **Streamlit**.

---

## 📌 Overview

This project trains a sentiment analysis model on the IMDB movie reviews dataset and exposes it through an interactive Streamlit UI. Users can type or paste a movie review, and the app will predict its sentiment in real time.

---

## 🗂️ Project Structure

```
NLP/
├── IMDB_app.py              # Streamlit app (inference/UI)
├── IMDB_Model.joblib        # Trained sentiment classification model
├── Vectorizer.joblib        # Fitted TF-IDF vectorizer
├── requirements.txt         # Python dependencies
├── NLP -1.ipynb             # Notebook: EDA / preprocessing / training
├── NLP-2(Advanced).ipynb    # Notebook: advanced experiments
├── IMDB Sentiment Review... # Dataset / related notebook
├── True_Fake_News_NLP_GloVe_LSTM-2.ipynb  # Related NLP experiment (separate task)
├── True and fake data/      # Data folder for the fake news task
└── venv/                    # Virtual environment (not tracked)
```

---

## ⚙️ Tech Stack

- **Python**
- **Streamlit** – web UI
- **scikit-learn** – `TfidfVectorizer` + classification model
- **joblib** – model/vectorizer serialization
- **pandas** – data handling
- **nltk** – text preprocessing (tokenization, stopwords, etc.)

---

## 🚀 Getting Started

### 1. Clone / navigate to the project folder
```bash
cd NLP
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run IMDB_app.py
```

The app will open at `http://localhost:8501`.

---

## 🧠 How It Works

1. **Load model & vectorizer** — `IMDB_Model.joblib` and `Vectorizer.joblib` are loaded using `joblib.load()`.
2. **User input** — the user types a movie review into a text area.
3. **Vectorization** — the input text is transformed using the pre-fitted `TfidfVectorizer`.
4. **Prediction** — the vectorized input is passed to the trained model to predict sentiment (Positive/Negative).
5. **Output** — the result is displayed on the Streamlit UI.

---

## 📁 Model & Vectorizer Paths

> ⚠️ Note: the current `model_path` and `vectorizer_path` in `IMDB_app.py` are hardcoded to a local Windows path:
> ```python
> model_path = r'C:\Users\Kaushal\Data Science\NLP\IMDB_Model.joblib'
> vectorizer_path = r'C:\Users\Kaushal\Data Science\NLP\Vectorizer.joblib'
> ```
> For portability (and before pushing to GitHub or deploying), replace these with **relative paths**, e.g.:
> ```python
> model_path = 'IMDB_Model.joblib'
> vectorizer_path = 'Vectorizer.joblib'
> ```

---

## 📋 Requirements

See `requirements.txt` for the full list of dependencies (Streamlit, scikit-learn, joblib, pandas, nltk, etc.).

---

## 🔮 Future Improvements

- Replace TF-IDF + classical ML with a fine-tuned transformer (e.g., DistilBERT) for higher accuracy
- Add confidence score / prediction probability display
- Add batch prediction (upload a CSV of reviews)
- Deploy on Streamlit Community Cloud / Hugging Face Spaces
- Fix hardcoded file paths for cross-platform portability

---

## 👤 Author

**Kaushal**