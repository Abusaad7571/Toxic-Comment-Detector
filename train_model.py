"""
Toxic Comment Detection - Model Training Script
================================================
"""

import os, re, pickle, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report)

warnings.filterwarnings('ignore')

try:
    import nltk
    for p in ['stopwords','punkt','wordnet']: nltk.download(p, quiet=True)
    from nltk.corpus import stopwords as _sw
    from nltk.stem import PorterStemmer
    STOP_WORDS = set(_sw.words('english')); STEMMER = PorterStemmer(); HAS_NLTK = True
except Exception:
    HAS_NLTK = False; STEMMER = None
    STOP_WORDS = {'i','me','my','we','our','you','your','he','him','his','she','her',
    'it','its','they','them','their','what','this','that','these','those','am','is',
    'are','was','were','be','been','have','has','had','do','does','did','a','an',
    'the','and','but','if','or','as','of','at','by','for','with','in','out','on',
    'to','from','up','not','so','no','nor','can','will','just','should','get','got',
    'say','like','make','know','think','go','well','also','more','very','only','own'}

try:
    from wordcloud import WordCloud; HAS_WC = True
except Exception:
    HAS_WC = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# ── dataset ──────────────────────────────────────────────────────────────────
def load_dataset():
    csv_path = os.path.join(BASE_DIR, 'data', 'train.csv')
    if os.path.exists(csv_path):
        print(f"[INFO] Loading Jigsaw dataset from {csv_path}")
        df = pd.read_csv(csv_path)
        cols = [c for c in ['toxic','severe_toxic','obscene','threat','insult','identity_hate'] if c in df.columns]
        df['label'] = (df[cols].sum(axis=1) > 0).astype(int) if cols else 0
        df = df[['comment_text','label']].dropna(); df.columns = ['text','label']
    else:
        print("[INFO] Generating synthetic dataset …"); df = _synthetic()
    print(f"[INFO] Shape: {df.shape}\n{df['label'].value_counts()}\n")
    return df

def _synthetic():
    toxic = [
        "You are a complete idiot and should be ashamed",
        "I hate you so much go kill yourself loser",
        "What a stupid moron you have no brain at all",
        "You disgust me you worthless piece of garbage",
        "Shut up you ugly fool nobody likes you here",
        "You are the dumbest person alive absolute trash",
        "I will destroy you pathetic disgusting loser",
        "Go to hell you absolute waste of space on earth",
        "You are a disgusting creature with zero value",
        "This idiot deserves to suffer for being so dumb",
        "Die in a fire you miserable excuse for human",
        "You are beyond stupid a complete utter moron",
        "Nobody wants you here just disappear forever",
        "You are sick psycho who needs to be locked away",
        "Revolting behavior from a brain dead imbecile",
        "Stop spreading filthy garbage opinions online",
        "You are racist trash and should be banned",
        "I despise every word that comes from your mouth",
        "What kind of degenerate writes something this stupid",
        "You are a cancer on this community get out now",
        "Brainless scum should not have internet access",
        "You are nothing but a bully and a coward",
        "Your opinions are worthless just like you are",
        "I hope something terrible happens to you soon",
        "You are toxic waste of oxygen on this planet",
        "Crawl back under your rock you nasty troll",
        "You are vile and utterly repulsive in every way",
        "Stop harassing people you disturbed freak",
        "Your entire existence is an embarrassment here",
        "Reported for being an insufferable moron online",
    ] * 6
    clean = [
        "I really enjoyed reading your thoughtful article today",
        "Thank you for sharing this wonderful perspective",
        "This is a great example of constructive discussion",
        "I learned something new from your comment thank you",
        "What a beautiful and kind response to a difficult topic",
        "I disagree with your point but respect your opinion",
        "Could you please elaborate on your second paragraph",
        "This article brought up interesting points I had not considered",
        "Great work on this project very well explained",
        "I appreciate the time you took to write this out",
        "Your analysis is spot on and very insightful",
        "Thanks for the helpful tips I will try them out",
        "What an interesting way to look at this problem",
        "I really appreciate your balanced view on this",
        "Well written and easy to understand excellent job",
        "I have a different perspective but yours is valid",
        "Thoughtful discussion is what we need more of",
        "You explained that concept in a very clear manner",
        "Looking forward to reading more of your posts",
        "That is a very fair and nuanced take on the issue",
        "Thanks for bringing this important topic to attention",
        "Your research seems thorough and well referenced",
        "This was a pleasure to read keep up the good work",
        "I think you make some excellent points here",
        "Very constructive feedback I will take it into account",
        "Such a positive contribution to this community",
        "Thank you for the detailed explanation and examples",
        "This is exactly the kind of content we need here",
        "Wonderful insight and well articulated thoughts",
        "I completely agree with your well reasoned argument",
    ] * 6
    texts  = toxic + clean
    labels = [1]*len(toxic) + [0]*len(clean)
    return pd.DataFrame({'text': texts, 'label': labels}).sample(frac=1, random_state=42).reset_index(drop=True)

# ── preprocessing ─────────────────────────────────────────────────────────────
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

# ── EDA ───────────────────────────────────────────────────────────────────────
def run_eda(df):
    print("[INFO] Running EDA …")
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    fig.patch.set_facecolor('#0f0f1a')
    for ax in axes: ax.set_facecolor('#1a1a2e')
    counts = df['label'].value_counts().sort_index()
    lnames  = ['Non-Toxic','Toxic']; colors = ['#00d4ff','#ff4757']
    axes[0].pie(counts.values, labels=lnames, colors=colors, autopct='%1.1f%%',
                startangle=90, textprops={'color':'white','fontsize':12},
                wedgeprops={'edgecolor':'#0f0f1a','linewidth':2})
    axes[0].set_title('Class Distribution', color='white', fontsize=14, pad=15)
    bars = axes[1].bar(lnames, counts.values, color=colors, edgecolor='none', width=0.5)
    axes[1].set_title('Comment Counts', color='white', fontsize=14)
    axes[1].set_xlabel('Class', color='#aaa'); axes[1].set_ylabel('Count', color='#aaa')
    axes[1].tick_params(colors='white')
    for spine in axes[1].spines.values(): spine.set_edgecolor('#333')
    for bar, v in zip(bars, counts.values):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+3, str(v), ha='center', color='white')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'class_distribution.png'), dpi=120, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()

    df2 = df.copy(); df2['text_len'] = df2['text'].str.split().str.len()
    fig, ax = plt.subplots(figsize=(12,5))
    fig.patch.set_facecolor('#0f0f1a'); ax.set_facecolor('#1a1a2e')
    for lbl, color, name in [(0,'#00d4ff','Non-Toxic'),(1,'#ff4757','Toxic')]:
        ax.hist(df2[df2['label']==lbl]['text_len'], bins=40, alpha=0.7, color=color, label=name, edgecolor='none')
    ax.set_title('Comment Length Distribution', color='white', fontsize=14)
    ax.set_xlabel('Word Count', color='#aaa'); ax.set_ylabel('Frequency', color='#aaa')
    ax.tick_params(colors='white'); ax.legend(facecolor='#1a1a2e', labelcolor='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#333')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'length_distribution.png'), dpi=120, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print("[INFO] EDA charts saved.\n")

# ── word clouds ───────────────────────────────────────────────────────────────
def generate_wordclouds(df):
    print("[INFO] Generating word visualisations …")
    cfgs = [(1,'wordcloud_toxic.png','#1a0000','#ff4757','Top Toxic Words'),
            (0,'wordcloud_nontoxic.png','#001a00','#2ed573','Top Non-Toxic Words')]
    for lbl, fname, bg, color, title in cfgs:
        corpus = ' '.join(df[df['label']==lbl]['cleaned'].tolist())
        if not corpus.strip(): continue
        path = os.path.join(STATIC_DIR, fname)
        if HAS_WC:
            wc = WordCloud(width=800, height=400, background_color=bg,
                           colormap='Reds' if lbl==1 else 'Greens',
                           max_words=150, collocations=False).generate(corpus)
            plt.figure(figsize=(10,5), facecolor=bg)
            plt.imshow(wc, interpolation='bilinear'); plt.axis('off')
            plt.tight_layout(pad=0)
            plt.savefig(path, dpi=120, bbox_inches='tight', facecolor=bg); plt.close()
        else:
            freq = {}
            for w in corpus.split(): freq[w] = freq.get(w,0)+1
            top = sorted(freq.items(), key=lambda x:x[1], reverse=True)[:25]
            if not top: continue
            ws, cs = zip(*top)
            fig, ax = plt.subplots(figsize=(10,6))
            fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
            ax.barh(list(reversed(ws)), list(reversed(cs)), color=color, edgecolor='none', height=0.7)
            ax.set_title(title, color='white', fontsize=13, pad=12)
            ax.set_xlabel('Frequency', color='#aaa'); ax.tick_params(colors='white')
            for spine in ax.spines.values(): spine.set_edgecolor('#333')
            plt.tight_layout()
            plt.savefig(path, dpi=120, bbox_inches='tight', facecolor=bg); plt.close()
    print("[INFO] Word visualisations saved.\n")

# ── train & evaluate ──────────────────────────────────────────────────────────
def train_and_evaluate(df):
    print("[INFO] Training model …")
    X, y = df['cleaned'], df['label']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)
    Xt = vec.fit_transform(X_tr); Xv = vec.transform(X_te)
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42)
    clf.fit(Xt, y_tr)
    yp = clf.predict(Xv)
    acc  = accuracy_score(y_te, yp)
    prec = precision_score(y_te, yp, zero_division=0)
    rec  = recall_score(y_te, yp, zero_division=0)
    f1   = f1_score(y_te, yp, zero_division=0)
    print("\n"+"="*50+"\n          MODEL EVALUATION RESULTS\n"+"="*50)
    print(f"  Accuracy  : {acc:.4f}\n  Precision : {prec:.4f}\n  Recall    : {rec:.4f}\n  F1 Score  : {f1:.4f}")
    print("="*50+"\n\nClassification Report:")
    print(classification_report(y_te, yp, target_names=['Non-Toxic','Toxic']))
    # confusion matrix
    cm = confusion_matrix(y_te, yp)
    fig, ax = plt.subplots(figsize=(7,6))
    fig.patch.set_facecolor('#0f0f1a'); ax.set_facecolor('#1a1a2e')
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                xticklabels=['Non-Toxic','Toxic'], yticklabels=['Non-Toxic','Toxic'],
                ax=ax, linewidths=1, linecolor='#0f0f1a', annot_kws={'size':16,'weight':'bold'})
    ax.set_title('Confusion Matrix', color='white', fontsize=14, pad=15)
    ax.set_xlabel('Predicted', color='#aaa', fontsize=12); ax.set_ylabel('Actual', color='#aaa', fontsize=12)
    ax.tick_params(colors='white'); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'confusion_matrix.png'), dpi=120, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    return clf, vec

# ── save ──────────────────────────────────────────────────────────────────────
def save_model(clf, vec):
    with open(os.path.join(MODEL_DIR,'model.pkl'),'wb') as f: pickle.dump(clf,f)
    with open(os.path.join(MODEL_DIR,'vectorizer.pkl'),'wb') as f: pickle.dump(vec,f)
    print("[INFO] Model and vectorizer saved to models/\n")

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_dataset()
    run_eda(df)
    print("[INFO] Preprocessing text …")
    df['cleaned'] = df['text'].apply(preprocess_text)
    generate_wordclouds(df)
    clf, vec = train_and_evaluate(df)
    save_model(clf, vec)
    print("[SUCCESS] Training complete!  Run  python app.py  to start the server.")
