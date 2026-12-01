"""
Modul Pelatihan Model Analisis Sentimen Sawit Papua AI
Sesuai dengan eksperimen pada notebook 02_sentimen_sawit_papua_nlp.ipynb
"""

import os
import re
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

# Pemetaan emoji ke kata emosional
EMOJI_MAP = {
    '😭': ' sedih ', '😢': ' sedih ', '🥺': ' sedih ', '💔': ' sedih ',
    '😡': ' marah ', '🤬': ' marah ', '😤': ' marah ',
    '😂': ' tawa ', '🤣': ' tawa ', '😹': ' tawa '
}

# Normalisasi kata tidak baku / slang media sosial
SLANG = {
    'gak': 'tidak', 'ga': 'tidak', 'ngga': 'tidak', 'nggak': 'tidak', 'enggak': 'tidak', 'engga': 'tidak',
    'tdk': 'tidak', 'gk': 'tidak', 'kagak': 'tidak', 'tak': 'tidak',
    'yg': 'yang', 'krn': 'karena', 'karna': 'karena', 'utk': 'untuk', 'dgn': 'dengan', 'dg': 'dengan',
    'sy': 'saya', 'gw': 'saya', 'gue': 'saya', 'aku': 'saya', 'lu': 'kamu', 'lo': 'kamu',
    'udah': 'sudah', 'udh': 'sudah', 'sdh': 'sudah', 'blm': 'belum', 'blum': 'belum',
    'tp': 'tapi', 'tpi': 'tapi', 'jgn': 'jangan', 'jng': 'jangan', 'dr': 'dari', 'sm': 'sama',
    'klo': 'kalau', 'kalo': 'kalau', 'klu': 'kalau', 'bs': 'bisa', 'knp': 'kenapa', 'kenapa': 'kenapa',
    'pd': 'pada', 'org': 'orang', 'bgt': 'banget', 'bget': 'banget', 'bnyk': 'banyak', 'byk': 'banyak',
    'hrs': 'harus', 'sbg': 'sebagai', 'smg': 'semoga', 'smoga': 'semoga', 'pak': 'bapak', 'pa': 'bapak',
    'bpk': 'bapak', 'bbm': 'bbm', 'indo': 'indonesia', 'skrg': 'sekarang', 'sekrang': 'sekarang',
    'tau': 'tahu', 'emg': 'memang', 'emang': 'memang', 'bener': 'benar', 'bnr': 'benar', 'mantul': 'mantap',
    'zolim': 'zalim', 'dzolim': 'zalim', 'dzalim': 'zalim', 'zholim': 'zalim',
}

# Stopword bahasa Indonesia (kata negasi sengaja dipertahankan untuk analisis sentimen)
STOPWORDS = set("""
yang dan di ke dari untuk pada dengan ini itu adalah juga atau dalam oleh sebagai agar saja lah kah
nih tuh deh sih dong kok lho loh ya yaa kan pun sih nya mah aja wkwk wkwkwk haha hehe
sebuah para akan dapat bisa ada lagi masih sangat sudah telah sedang
""".split())

def bersihkan_teks(teks):
    """Fungsi pembersihan dan normalisasi teks bahasa Indonesia."""
    t = str(teks).lower()
    for emoji, kata in EMOJI_MAP.items():
        t = t.replace(emoji, kata)
    t = re.sub(r'http\S+|www\.\S+', ' ', t)      # hapus URL
    t = re.sub(r'@\w+', ' ', t)                   # hapus mention
    t = t.replace('#', ' ')                        # hashtag -> kata biasa
    t = re.sub(r'[^a-z\s]', ' ', t)               # hapus angka, tanda baca, karakter asing
    t = re.sub(r'(.)\1{2,}', r'\1', t)            # kata berulang (misal: sawittt -> sawit)
    tokens = [SLANG.get(w, w) for w in t.split()]
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 1]
    return ' '.join(tokens)

def train_and_save_models(dataset_path='dataset_sentimen_sawit_papua_final.csv', models_dir='models'):
    """Melatih TF-IDF, Linear SVM (Calibrated), dan Logistic Regression lalu menyimpannya."""
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset {dataset_path} tidak ditemukan!")

    print(f"[*] Membaca dataset dari: {dataset_path}")
    df = pd.read_csv(dataset_path)

    # Pra-pemrosesan data
    df = df.dropna(subset=['text', 'label'])
    df['text'] = df['text'].astype(str).str.strip()
    df = df[df['text'].str.len() >= 3]
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

    print(f"[*] Melakukan pembersihan teks ({len(df)} baris)...")
    df['text_clean'] = df['text'].apply(bersihkan_teks)
    df = df[df['text_clean'].str.strip() != ''].reset_index(drop=True)

    X = df['text_clean']
    y = df['label']

    print(f"[*] Ekstraksi fitur TF-IDF (N-gram 1-2)...")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(X)

    # 1. Model Utama: Linear SVM dengan CalibratedClassifierCV (agar menghasilkan probabilitas)
    print(f"[*] Melatih Model Utama: Linear SVM (Calibrated)...")
    base_svm = LinearSVC(class_weight='balanced', random_state=42)
    svm_calibrated = CalibratedClassifierCV(base_svm, cv=3)
    svm_calibrated.fit(X_tfidf, y)

    # 2. Model Pembanding: Logistic Regression (sesuai notebook eksperimen)
    print(f"[*] Melatih Model Pembanding: Logistic Regression...")
    logreg_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    logreg_model.fit(X_tfidf, y)

    # Simpan artefak model
    svm_path = os.path.join(models_dir, 'sentiment_model.pkl')
    logreg_path = os.path.join(models_dir, 'sentiment_model_pembanding.pkl')
    tfidf_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    classes_path = os.path.join(models_dir, 'label_classes.pkl')

    joblib.dump(svm_calibrated, svm_path)
    joblib.dump(logreg_model, logreg_path)
    joblib.dump(tfidf, tfidf_path)
    joblib.dump(list(svm_calibrated.classes_), classes_path)

    print(f"[V] Semua model berhasil disimpan di folder '{models_dir}':")
    print(f"    - {svm_path}")
    print(f"    - {logreg_path}")
    print(f"    - {tfidf_path}")
    print(f"    - {classes_path}")

    return svm_calibrated, logreg_model, tfidf, list(svm_calibrated.classes_)

if __name__ == '__main__':
    train_and_save_models()
