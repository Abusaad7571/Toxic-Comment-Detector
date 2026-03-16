# ToxiScan — Toxic Comment Detection System

A full end-to-end ML pipeline + Flask web app that detects toxic comments in real time.

---

## Project Structure

```
toxic_comment_detector/
│
├── app.py               # Flask web server + prediction endpoint
├── train_model.py       # Data loading, preprocessing, training, evaluation
├── requirements.txt     # Python dependencies
│
├── data/                # Place train.csv here (Jigsaw dataset)
│   └── train.csv        # (optional – synthetic data used if absent)
│
├── models/              # Saved artefacts (created by train_model.py)
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── static/              # CSS, JS, generated charts/wordclouds
│   ├── style.css
│   ├── main.js
│   ├── class_distribution.png   # generated
│   ├── length_distribution.png  # generated
│   ├── confusion_matrix.png     # generated
│   ├── wordcloud_toxic.png      # generated
│   └── wordcloud_nontoxic.png   # generated
│
└── templates/
    └── index.html       # Single-page frontend
```

---

## Quick Start (5 steps)

### 1. Clone / download the project

```bash
cd toxic_comment_detector
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Add the Jigsaw dataset

Download **train.csv** from  
https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data  
and place it in the `data/` folder.

If you skip this step, the trainer will automatically generate a
synthetic dataset so you can still run everything.

### 5. Train the model

```bash
python train_model.py
```

This will:
- Load (or generate) the dataset
- Run EDA and save charts to `static/`
- Preprocess text (lowercase → strip punctuation → remove stopwords → stem)
- Build TF-IDF features (10 000 unigrams + bigrams)
- Train a Logistic Regression classifier
- Print Accuracy / Precision / Recall / F1 + full classification report
- Save `models/model.pkl` and `models/vectorizer.pkl`
- Generate word clouds

### 6. Launch the web app

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## ML Pipeline Overview

| Step | Details |
|------|---------|
| **Data** | Jigsaw Toxic Comment dataset (binary label) |
| **Preprocessing** | Lowercase → remove URLs → strip punctuation → tokenise → remove stopwords → Porter stemming |
| **Features** | TF-IDF, 10 000 features, unigrams + bigrams, sublinear TF |
| **Model** | Logistic Regression (`class_weight='balanced'`) |
| **Evaluation** | Accuracy, Precision, Recall, F1 (weighted) + confusion matrix |
| **Serialisation** | `pickle` → `models/` |

---

## API Reference

### `POST /predict`

**Request body (JSON)**
```json
{ "comment": "Your comment text here" }
```

**Response (JSON)**
```json
{
  "prediction":    "Toxic",
  "label":         1,
  "toxic_prob":    87.43,
  "nontoxic_prob": 12.57,
  "cleaned_text":  "preprocessed version of your comment"
}
```

---

## Notes

- Press **Ctrl + Enter** inside the text box to submit quickly.
- The app ships with sample comments — click the chips to load them.
- Charts regenerate every time you run `train_model.py`.
