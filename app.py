"""
=============================================================================
SAWIT PAPUA AI - Backend Flask Application
Sistem Analisis Sentimen Opini Masyarakat Terhadap Penanaman Kelapa Sawit di Papua
Menggunakan Natural Language Processing (NLP) & Machine Learning (SVM & Logistic Regression)
=============================================================================
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory

# Inisialisasi Flask (Mendukung template di root folder atau templates/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(CURRENT_DIR, 'templates') if os.path.isdir(os.path.join(CURRENT_DIR, 'templates')) else CURRENT_DIR

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=CURRENT_DIR
)

MODELS_DIR = os.path.join(CURRENT_DIR, 'models')
DATASET_PATH = os.path.join(CURRENT_DIR, 'dataset_sentimen_sawit_papua_final.csv')

# =============================================================================
# PRA-PEMROSESAN TEKS (NLP) SESUAI NOTEBOOK RISET
# =============================================================================
EMOJI_MAP = {
    '😭': ' sedih ', '😢': ' sedih ', '🥺': ' sedih ', '💔': ' sedih ',
    '😡': ' marah ', '🤬': ' marah ', '😤': ' marah ',
    '😂': ' tawa ', '🤣': ' tawa ', '😹': ' tawa '
}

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

STOPWORDS = set("""
yang dan di ke dari untuk pada dengan ini itu adalah juga atau dalam oleh sebagai agar saja lah kah
nih tuh deh sih dong kok lho loh ya yaa kan pun sih nya mah aja wkwk wkwkwk haha hehe
sebuah para akan dapat bisa ada lagi masih sangat sudah telah sedang
""".split())

def bersihkan_teks(teks):
    """Pembersihan, normalisasi slang, dan penghapusan stopword bahasa Indonesia."""
    t = str(teks).lower()
    for emoji, kata in EMOJI_MAP.items():
        t = t.replace(emoji, kata)
    t = re.sub(r'http\S+|www\.\S+', ' ', t)      # hapus URL
    t = re.sub(r'@\w+', ' ', t)                   # hapus mention
    t = t.replace('#', ' ')                        # hashtag -> kata biasa
    t = re.sub(r'[^a-z\s]', ' ', t)               # hapus angka, tanda baca, simbol
    t = re.sub(r'(.)\1{2,}', r'\1', t)            # sawittt -> sawit
    tokens = [SLANG.get(w, w) for w in t.split()]
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 1]
    return ' '.join(tokens)

# =============================================================================
# PEMUATAN MODEL & ARTEFAK MACHINE LEARNING
# =============================================================================
model_svm = None
model_logreg = None
tfidf_vectorizer = None
label_classes = ['netral', 'setuju', 'tidak setuju']

def inisialisasi_model():
    """Memuat model dari folder models/, jika belum ada otomatis melatih dari dataset."""
    global model_svm, model_logreg, tfidf_vectorizer, label_classes

    svm_path = os.path.join(MODELS_DIR, 'sentiment_model.pkl')
    logreg_path = os.path.join(MODELS_DIR, 'sentiment_model_pembanding.pkl')
    tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    classes_path = os.path.join(MODELS_DIR, 'label_classes.pkl')

    perlu_training = not (os.path.exists(svm_path) and os.path.exists(logreg_path) and os.path.exists(tfidf_path))

    if perlu_training:
        print("[*] File model belum ditemukan, memulai proses pelatihan otomatis...")
        from train_model import train_and_save_models
        train_and_save_models(DATASET_PATH, MODELS_DIR)

    print("[*] Memuat model dan vectorizer ke dalam memori...")
    model_svm = joblib.load(svm_path)
    tfidf_vectorizer = joblib.load(tfidf_path)

    if os.path.exists(logreg_path):
        model_logreg = joblib.load(logreg_path)

    if os.path.exists(classes_path):
        label_classes = joblib.load(classes_path)
    else:
        label_classes = list(model_svm.classes_)

    print("[V] Model SAWIT PAPUA AI siap melayani inferensi!")

# Panggil inisialisasi saat aplikasi dimulai
inisialisasi_model()

# =============================================================================
# ROUTING & ENDPOINTS
# =============================================================================

@app.route('/')
def home():
    """Menampilkan halaman utama landing page."""
    # Cari index.html baik di templates/ maupun di root folder
    if os.path.exists(os.path.join(TEMPLATES_DIR, 'index.html')):
        return render_template('index.html')
    elif os.path.exists(os.path.join(CURRENT_DIR, 'index.html')):
        return send_from_directory(CURRENT_DIR, 'index.html')
    return "Error: File index.html tidak ditemukan.", 404

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """
    Endpoint API untuk mengklasifikasikan sentimen teks.
    Menerima JSON: { "text": "...", "model": "svm" | "logreg" }
    """
    try:
        data = request.get_json(silent=True) or request.form
        teks_asli = data.get('text', '').strip()
        tipe_model = data.get('model', 'svm').lower()

        if not teks_asli:
            return jsonify({
                'status': 'error',
                'message': 'Teks opini tidak boleh kosong.'
            }), 400

        # Tahap Preprocessing NLP
        teks_bersih = bersihkan_teks(teks_asli)

        if not teks_bersih:
            teks_bersih = teks_asli.lower()

        # Ekstraksi Fitur TF-IDF
        vektor_fitur = tfidf_vectorizer.transform([teks_bersih])

        # Pemilihan Model
        if tipe_model in ('logreg', 'lr') and model_logreg is not None:
            model_aktif = model_logreg
            nama_model = "Logistic Regression"
        else:
            model_aktif = model_svm
            nama_model = "Linear SVM (Calibrated)"

        # Prediksi Label & Probabilitas
        prediksi_label = model_aktif.predict(vektor_fitur)[0]
        probabilitas = model_aktif.predict_proba(vektor_fitur)[0]
        kelas_list = list(model_aktif.classes_)

        # Susun probabilitas per kelas
        prob_dict = {}
        for idx, kls in enumerate(kelas_list):
            prob_dict[kls] = round(float(probabilitas[idx]) * 100, 2)

        persentase_yakin = prob_dict.get(prediksi_label, 0.0)

        # Pemetaan ke Kategori Sentimen / Sikap Publik Sesuai Penelitian
        if prediksi_label == 'setuju':
            sentimen = 'Setuju'
            status_lengkap = "SETUJU terhadap penanaman kelapa sawit di Papua"
            detail = (
                "Opini teridentifikasi mendukung (SETUJU) terhadap penanaman kelapa sawit di Papua. "
                "Teks menekankan aspek positif seperti pembukaan lapangan kerja baru, peningkatan infrastruktur daerah, "
                "kemitraan petani lokal, dan penguatan ekonomi masyarakat Papua."
            )
        elif prediksi_label == 'tidak setuju':
            sentimen = 'Tidak Setuju'
            status_lengkap = "TIDAK SETUJU terhadap penanaman kelapa sawit di Papua"
            detail = (
                "Opini teridentifikasi mengkritik atau menolak (TIDAK SETUJU) penanaman kelapa sawit di Papua. "
                "Teks memuat kekhawatiran terkait perlindungan hutan adat Papua, potensi konflik hak ulayat, "
                "ancaman deforestasi, dan degradasi keanekaragaman hayati endemik."
            )
        else:
            sentimen = 'Netral'
            status_lengkap = "NETRAL / tidak menunjukkan sikap yang jelas"
            detail = (
                "Opini teridentifikasi bersikap NETRAL. Teks cenderung menyampaikan informasi regulasi pemerintah, "
                "fakta administratif perizinan, atau menimbang kedua sisi tanpa keberpihakan emosional yang eksplisit."
            )

        # Standarisasi nilai probabilitas kelas
        prob_setuju = prob_dict.get('setuju', 0.0)
        prob_netral = prob_dict.get('netral', 0.0)
        prob_tidak_setuju = prob_dict.get('tidak setuju', 0.0)

        return jsonify({
            'status': 'success',
            'original_text': teks_asli,
            'cleaned_text': teks_bersih,
            'model_used': nama_model,
            'label': prediksi_label,
            'sentiment': sentimen,
            'status_lengkap': status_lengkap,
            'confidence': persentase_yakin,
            'probabilities': {
                'setuju': prob_setuju,
                'netral': prob_netral,
                'tidak_setuju': prob_tidak_setuju,
                # Kompatibilitas alias positif/negatif
                'positif': prob_setuju,
                'negatif': prob_tidak_setuju
            },
            'detail': detail
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Terjadi kesalahan pemrosesan model: {str(e)}'
        }), 500

@app.route('/api/status', methods=['GET'])
def api_status():
    """Mengecek status ketersediaan model dan sistem backend."""
    return jsonify({
        'status': 'online',
        'app_name': 'SAWIT PAPUA AI',
        'models_loaded': {
            'svm_calibrated': model_svm is not None,
            'logistic_regression': model_logreg is not None,
            'tfidf_vectorizer': tfidf_vectorizer is not None
        },
        'classes': label_classes
    })

# =============================================================================
# EKSEKUSI APLIKASI
# =============================================================================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 65)
    print("   SAWIT PAPUA AI - SERVER FLASK AKTIF")
    print("   Buka browser pada alamat: http://127.0.0.1:5000")
    print("=" * 65 + "\n")
    app.run(host='127.0.0.1', port=port, debug=True)
