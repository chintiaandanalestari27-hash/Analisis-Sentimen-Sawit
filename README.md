# 🌴 SAWIT PAPUA AI — Analisis Sentimen Opini Masyarakat terhadap Penanaman Kelapa Sawit di Papua

SAWIT PAPUA AI merupakan proyek riset Ilmu Komputer berbasis **Natural Language Processing (NLP)** dan **Machine Learning** untuk mengklasifikasikan opini berbahasa Indonesia mengenai penanaman kelapa sawit di Papua ke dalam tiga kategori: **Setuju, Netral, dan Tidak Setuju**.

Sistem menggunakan **Linear Support Vector Machine (SVM) terkalibrasi** sebagai model utama dan **Logistic Regression** sebagai model pembanding. Antarmuka web terintegrasi dengan backend Flask untuk melakukan analisis teks secara interaktif.

[Website GitHub Pages](https://chintiaandanalestari27-hash.github.io/Analisis-Sentimen-Sawit/) | [Repository GitHub](https://github.com/chintiaandanalestari27-hash/Analisis-Sentimen-Sawit)

## Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Fitur Utama](#fitur-utama)
- [Kategori Sentimen](#kategori-sentimen)
- [Metodologi Penelitian](#metodologi-penelitian)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi dan Menjalankan Aplikasi](#instalasi-dan-menjalankan-aplikasi)
- [Cara Penggunaan](#cara-penggunaan)
- [Dokumentasi API](#dokumentasi-api)
- [Catatan dan Batasan](#catatan-dan-batasan)

## Gambaran Umum

Pengembangan perkebunan kelapa sawit di Papua memunculkan berbagai pandangan mengenai manfaat ekonomi, kesempatan kerja, pembangunan infrastruktur, kelestarian lingkungan, dan perlindungan hak masyarakat adat. Proyek ini memanfaatkan NLP untuk mengolah teks opini dan mengidentifikasi kecenderungan sikap yang terkandung di dalamnya.

Aplikasi menyediakan halaman informasi penelitian serta portal pengujian model NLP. Pengguna dapat memasukkan opini, memilih algoritma klasifikasi, dan melihat hasil analisis tanpa harus menjalankan kode pemodelan secara manual.

## Tujuan Penelitian

1. Mengidentifikasi pola opini mengenai penanaman kelapa sawit di Papua.
2. Mengelompokkan opini ke dalam kategori Setuju, Netral, dan Tidak Setuju.
3. Menerapkan pemrosesan bahasa alami untuk teks berbahasa Indonesia dan membandingkan dua algoritma klasifikasi.
4. Menyajikan keluaran analisis secara informatif melalui antarmuka web interaktif.

## Fitur Utama

- Landing page berisi Beranda, Tentang Project, Tujuan, Metodologi, Kategori Sentimen, Teknologi, dan Mulai Analisis.
- Portal pengujian dengan kolom input opini dan pilihan Linear SVM atau Logistic Regression.
- Tiga contoh opini siap pakai sesuai kategori sentimen.
- Tombol **Mulai Analisis Sekarang** dan **Reset**.
- Preprocessing teks otomatis dan ekstraksi fitur TF-IDF pada backend.
- Hasil klasifikasi, tingkat keyakinan prediksi, nama model aktif, serta batang persentase setiap kategori.
- Tampilan teks hasil preprocessing dan interpretasi umum sesuai kategori prediksi.
- REST API untuk analisis sentimen dan pemeriksaan status backend.
- Mode standalone sebagai simulasi apabila backend Flask tidak dapat diakses.

## Kategori Sentimen

| Kategori | Label dataset | Keterangan |
| --- | --- | --- |
| Setuju | `setuju` | Dukungan terhadap penanaman sawit, misalnya karena manfaat ekonomi dan kesempatan kerja. |
| Netral | `netral` | Pernyataan informatif atau opini tanpa sikap mendukung maupun menolak yang jelas. |
| Tidak Setuju | `tidak setuju` | Penolakan atau kritik, misalnya terkait deforestasi, lingkungan, dan hak masyarakat adat. |

## Metodologi Penelitian

### 1. Pengumpulan dan persiapan dataset

Dataset disimpan dalam `dataset_sentimen_sawit_papua_final.csv` dengan kolom utama `text` (isi opini) dan `label` (kategori sentimen). Modul pelatihan membuang data kosong, teks dengan panjang kurang dari tiga karakter, duplikasi teks, dan data yang kosong setelah pembersihan.

### 2. Preprocessing teks

Fungsi `bersihkan_teks()` pada backend dan modul pelatihan menerapkan:

1. Case folding: mengubah teks menjadi huruf kecil.
2. Normalisasi emoji tertentu menjadi kata yang mewakili ekspresi.
3. Cleansing: menghapus URL, mention, angka dan simbol; tanda pagar dihapus tanpa membuang kata tagarnya.
4. Normalisasi karakter berulang, misalnya `sawittt` menjadi `sawit`.
5. Tokenisasi sederhana berdasarkan spasi dan normalisasi slang, misalnya `gak` menjadi `tidak`.
6. Stopword removal dan penghapusan token satu karakter. Kata negasi seperti `tidak` dipertahankan.

Token yang tersisa digabung kembali menjadi teks bersih. Stemming disebutkan pada bagian metodologi website, tetapi belum diterapkan dalam fungsi preprocessing backend dan modul pelatihan saat ini.

### 3. Ekstraksi fitur TF-IDF

Teks bersih diubah menjadi vektor numerik menggunakan `TfidfVectorizer` dengan konfigurasi `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.9`, dan `sublinear_tf=True`.

### 4. Pelatihan model klasifikasi

| Model | Implementasi | Konfigurasi |
| --- | --- | --- |
| Linear SVM (Calibrated) | `LinearSVC` dan `CalibratedClassifierCV` | `class_weight='balanced'`, `random_state=42`, kalibrasi `cv=3` |
| Logistic Regression | `LogisticRegression` | `max_iter=1000`, `class_weight='balanced'`, `random_state=42` |

Kalibrasi SVM memungkinkan backend menghasilkan probabilitas melalui `predict_proba()`. Model dan vectorizer disimpan menggunakan Joblib.

### 5. Evaluasi model

Metodologi penelitian pada website mencakup Confusion Matrix, Precision, Recall, dan F1-Score untuk menilai kinerja klasifikasi. Notebook `02_sentimen_sawit_papua_nlp.ipynb` merupakan berkas eksperimen penelitian yang dapat ditinjau untuk hasil evaluasi. Modul `train_model.py` melatih model aplikasi pada seluruh data yang lolos pembersihan; modul ini tidak menjalankan evaluasi holdout atau mencetak metrik tersebut. README ini tidak mencantumkan angka evaluasi yang belum diverifikasi.

### 6. Prediksi dan visualisasi hasil

```mermaid
flowchart TD
    A[Input opini dan pemilihan model] --> B[Preprocessing teks]
    B --> C[Transformasi TF-IDF]
    C --> D[Linear SVM atau Logistic Regression]
    D --> E[Prediksi label dan probabilitas]
    E --> F[Respons JSON dari Flask]
    F --> G[Tampilan hasil pada website]
```

Portal pengujian menampilkan label, confidence, persentase setiap kelas, hasil preprocessing, dan penjelasan umum berdasarkan kelas prediksi.

## Teknologi yang Digunakan

| Teknologi | Fungsi |
| --- | --- |
| Python | Implementasi NLP dan model klasifikasi |
| Flask | Backend web dan REST API |
| Pandas | Pembacaan dan persiapan dataset |
| NumPy | Pustaka komputasi numerik |
| Scikit-learn | TF-IDF, SVM, kalibrasi, dan Logistic Regression |
| Joblib | Penyimpanan dan pemuatan artefak model |
| HTML, CSS, JavaScript | Antarmuka, interaksi, dan visualisasi hasil |
| Jupyter Notebook | Berkas eksperimen penelitian |
| GitHub Pages | Hosting antarmuka statis |

## Struktur Proyek

Struktur berikut merangkum berkas utama dan artefak yang dibutuhkan atau dihasilkan saat pelatihan.

```text
Analisis-Sentimen-Sawit/
├── models/
│   ├── sentiment_model.pkl
│   ├── sentiment_model_pembanding.pkl
│   ├── tfidf_vectorizer.pkl
│   └── label_classes.pkl
├── templates/
│   └── index.html
├── 02_sentimen_sawit_papua_nlp.ipynb
├── app.py
├── dataset_sentimen_sawit_papua_final.csv
├── index.html
├── requirements.txt
├── train_model.py
└── README.md
```

`templates/index.html` digunakan oleh Flask; `index.html` pada direktori utama menyediakan halaman statis. Folder `models/` berisi artefak untuk inferensi, yang dapat dibuat ulang melalui `train_model.py`.

## Instalasi dan Menjalankan Aplikasi

### Persyaratan

Python 3 dengan versi yang kompatibel dengan dependensi (disarankan Python 3.10 atau lebih baru), pip, dan Git.

### 1. Clone repository

```bash
git clone https://github.com/chintiaandanalestari27-hash/Analisis-Sentimen-Sawit.git
cd Analisis-Sentimen-Sawit
```

### 2. Buat dan aktifkan virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
venv\Scripts\activate.bat
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Instal dependensi

```bash
pip install -r requirements.txt
```

Isi dependensi proyek:

```text
flask>=3.0.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
joblib>=1.3.0
```

### 4. Siapkan model

Pastikan dataset tersedia di direktori utama. Aplikasi akan melatih ulang model secara otomatis jika artefak SVM, Logistic Regression, atau TF-IDF tidak ditemukan. Pelatihan manual juga dapat dilakukan:

```bash
python train_model.py
```

### 5. Jalankan server Flask

```bash
python app.py
```

Buka [http://127.0.0.1:5000](http://127.0.0.1:5000) pada browser. Server menggunakan port 5000 secara default dan hanya diikat ke alamat loopback. Mode debug digunakan untuk pengembangan lokal.

## Cara Penggunaan

### Mode localhost (Live Model)

1. Jalankan server Flask dan buka alamat localhost.
2. Pilih menu **Mulai Analisis**.
3. Masukkan teks opini atau pilih salah satu contoh opini yang tersedia.
4. Pilih Linear SVM (Calibrated) atau Logistic Regression.
5. Klik **Mulai Analisis Sekarang**.
6. Periksa indikator **Live Model**, nama algoritma, label hasil, probabilitas ketiga kelas, dan teks hasil preprocessing.
7. Klik **Reset** untuk membersihkan input dan menyembunyikan hasil sebelumnya.

### Mode GitHub Pages (Standalone)

Buka [demo website](https://chintiaandanalestari27-hash.github.io/Analisis-Sentimen-Sawit/). GitHub Pages menyajikan frontend statis, bukan server Python Flask. Ketika permintaan API gagal, frontend menyediakan simulasi berdasarkan pencocokan kata kunci dengan nilai persentase yang telah ditentukan.

| Aspek | Live Model | Standalone |
| --- | --- | --- |
| Pemrosesan | Backend Flask | JavaScript pada browser |
| Klasifikasi | Model SVM atau Logistic Regression terlatih | Aturan kata kunci |
| Persentase | Probabilitas model | Nilai simulasi |
| Kegunaan | Pengujian inferensi model | Demonstrasi antarmuka |

> Mode Standalone juga dapat muncul di localhost apabila permintaan API gagal. Pastikan indikator Live Model terlihat sebelum menggunakan keluaran untuk pengujian penelitian.

## Dokumentasi API

### `GET /`

Menampilkan halaman utama aplikasi.

### `POST /api/analyze`

Menerima teks opini dan pilihan model. Contoh request JSON:

```json
{
  "text": "Penanaman kelapa sawit dapat membuka lapangan kerja bagi masyarakat Papua.",
  "model": "svm"
}
```

| Parameter | Keterangan |
| --- | --- |
| `text` | Teks opini, wajib diisi. |
| `model` | `svm` (default), `logreg`, atau alias `lr` untuk Logistic Regression. |

Contoh format respons berhasil (angka dan isi hasil hanya ilustrasi, bukan pengujian aktual):

```json
{
  "status": "success",
  "original_text": "Penanaman kelapa sawit dapat membuka lapangan kerja bagi masyarakat Papua.",
  "cleaned_text": "penanaman kelapa sawit membuka lapangan kerja bagi masyarakat papua",
  "model_used": "Linear SVM (Calibrated)",
  "label": "setuju",
  "sentiment": "Setuju",
  "status_lengkap": "SETUJU terhadap penanaman kelapa sawit di Papua",
  "confidence": 85.5,
  "probabilities": {
    "setuju": 85.5,
    "netral": 10.0,
    "tidak_setuju": 4.5,
    "positif": 85.5,
    "negatif": 4.5
  },
  "detail": "Penjelasan umum berdasarkan kategori prediksi."
}
```

`positif` dan `negatif` adalah alias kompatibilitas untuk `setuju` dan `tidak_setuju`, bukan kelas tambahan. Respons HTTP 400 diberikan untuk teks kosong, sedangkan HTTP 500 digunakan ketika terjadi kesalahan pemrosesan. Jika model pembanding tidak tersedia atau parameter model tidak dikenali, backend menggunakan SVM.

### `GET /api/status`

Memeriksa status backend, model SVM, Logistic Regression, TF-IDF, dan daftar kelas. Akses [http://127.0.0.1:5000/api/status](http://127.0.0.1:5000/api/status) setelah server aktif. Field `models_loaded` memuat `svm_calibrated`, `logistic_regression`, dan `tfidf_vectorizer`.

## Catatan dan Batasan

- Prediksi model dipengaruhi kualitas dataset dan pelabelan; tidak mewakili seluruh pendapat masyarakat Papua.
- Confidence merupakan probabilitas untuk label yang diprediksi, bukan nilai akurasi penelitian.
- Penjelasan hasil bersifat umum berdasarkan kelas, bukan ekstraksi alasan spesifik dari teks pengguna.
- Evaluasi penelitian harus menggunakan rancangan pengujian yang tepat dan bukan hasil simulasi frontend.
- Jika artefak model tidak kompatibel dengan versi Scikit-learn yang terpasang, latih ulang melalui `python train_model.py`.
- Untuk menguji model asli gunakan localhost, bukan sekadar membuka file HTML atau GitHub Pages.

---

**SAWIT PAPUA AI** — Research Project • Ilmu Komputer
