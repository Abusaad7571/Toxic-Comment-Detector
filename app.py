"""
Toxic Comment Detection – Flask Web Application
"""

import os, re, pickle, warnings
from flask import Flask, render_template, request, jsonify
warnings.filterwarnings('ignore')

try:
    import nltk
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords as _sw
    from nltk.stem import PorterStemmer
    STOP_WORDS = set(_sw.words('english')); STEMMER = PorterStemmer()
except Exception:
    STEMMER = None
    STOP_WORDS = {'i','me','my','we','our','you','your','he','him','his','she','her',
    'it','its','they','them','their','what','this','that','these','those','am','is',
    'are','was','were','be','been','have','has','had','do','does','did','a','an',
    'the','and','but','if','or','as','of','at','by','for','with','in','out','on',
    'to','from','up','not','so','no','nor','can','will','just','should','get','got',
    'say','like','make','know','think','go','well','also','more','very','only','own'}

app = Flask(__name__)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

def _load(fname):
    path = os.path.join(MODEL_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{fname}' not found. Run python train_model.py first.")
    with open(path,'rb') as f: return pickle.load(f)

try:
    model      = _load('model.pkl')
    vectorizer = _load('vectorizer.pkl')
    print("[INFO] Model loaded OK.")
except FileNotFoundError as e:
    model = vectorizer = None
    print(f"[WARNING] {e}")

def _stem(w):
    if STEMMER: return STEMMER.stem(w)
    for s in ('ingly','ness','ment','tion','able','ible','ing','ed','er','ly','es','s'):
        if w.endswith(s) and len(w)-len(s)>=3: return w[:-len(s)]
    return w

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+','',text)
    text = re.sub(r'[^a-z\s]','',text)
    text = re.sub(r'\s+',' ',text).strip()
    tokens = [_stem(t) for t in text.split() if t not in STOP_WORDS and len(t)>2]
    return ' '.join(tokens)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 503
    data    = request.get_json(force=True)
    comment = data.get('comment','').strip()
    if not comment:
        return jsonify({'error': 'Please enter a comment.'}), 400
    cleaned  = preprocess_text(comment)
    features = vectorizer.transform([cleaned])
    pred     = int(model.predict(features)[0])
    proba    = model.predict_proba(features)[0]
    return jsonify({
        'prediction':    'Toxic' if pred==1 else 'Non-Toxic',
        'label':         pred,
        'toxic_prob':    round(float(proba[1])*100, 2),
        'nontoxic_prob': round(float(proba[0])*100, 2),
        'cleaned_text':  cleaned,
    })

@app.route('/health')
def health():
    return jsonify({'status':'ok','model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
