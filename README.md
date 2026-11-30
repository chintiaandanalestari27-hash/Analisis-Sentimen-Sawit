# 🌴 SAWIT PAPUA AI --- Analisis Sentimen Opini Masyarakat terhadap Penanaman Kelapa Sawit di Papua

SAWIT PAPUA AI merupakan aplikasi analisis sentimen berbasis **Natural
Language Processing (NLP)** dan **Machine Learning** untuk
mengidentifikasi sikap atau opini masyarakat terhadap penanaman kelapa
sawit di Papua. Aplikasi ini mengklasifikasikan teks ke dalam tiga
kategori, yaitu **Setuju**, **Tidak Setuju**, dan **Netral**.

Proyek ini menyediakan antarmuka berbasis web menggunakan Flask sehingga
pengguna dapat memasukkan teks opini dan memperoleh hasil klasifikasi
sentimen beserta tingkat probabilitas prediksinya.

## 📌 Daftar Isi

-   [Gambaran Umum](#-gambaran-umum)
-   [Fitur Utama](#-fitur-utama)
-   [Metode dan Alur Analisis](#-metode-dan-alur-analisis)
-   [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
-   [Struktur Proyek](#-struktur-proyek)
-   [Persyaratan Sistem](#-persyaratan-sistem)
-   [Instalasi dan Menjalankan
    Aplikasi](#-instalasi-dan-menjalankan-aplikasi)
-   [Penggunaan API](#-penggunaan-api)
-   [Kategori Sentimen](#-kategori-sentimen)
-   [Catatan](#-catatan)

## 🎯 Gambaran Umum

Penanaman kelapa sawit di Papua merupakan isu yang dapat memunculkan
beragam pandangan di masyarakat. Di satu sisi, pengembangan perkebunan
sawit sering dikaitkan dengan peluang ekonomi, lapangan kerja, dan
pembangunan infrastruktur. Di sisi lain, isu ini juga berkaitan dengan
perlindungan hutan adat, hak ulayat, deforestasi, serta kelestarian
keanekaragaman hayati.

SAWIT PAPUA AI dikembangkan untuk membantu mengidentifikasi
kecenderungan sikap masyarakat berdasarkan teks opini. Dengan
memanfaatkan NLP dan algoritma klasifikasi, teks yang dimasukkan akan
diproses dan diprediksi ke dalam salah satu dari tiga kategori sentimen.

> **Catatan:** Hasil klasifikasi merupakan prediksi model berdasarkan
> data dan proses pelatihan yang digunakan. Hasil tersebut tidak secara
> otomatis mewakili keseluruhan pendapat masyarakat Papua.

## ✨ Fitur Utama

-   **Analisis sentimen teks** untuk mengklasifikasikan opini masyarakat
    mengenai penanaman kelapa sawit di Papua.
-   **Tiga kategori klasifikasi**, yaitu Setuju, Tidak Setuju, dan
    Netral.
-   **Pilihan model klasifikasi**, yaitu Linear SVM (Calibrated) dan
    Multinomial Naive Bayes.
-   **Preprocessing teks otomatis**, termasuk pembersihan teks,
    normalisasi kata tidak baku, dan penghapusan stopword.
-   **Ekstraksi fitur TF-IDF** untuk mengubah teks menjadi representasi
    numerik.
-   **Informasi probabilitas prediksi** yang menampilkan persentase
    setiap kategori sentimen.
-   **Tampilan berbasis web** yang dibangun menggunakan Flask.
-   **API analisis dan status sistem** untuk mendukung komunikasi antara
    antarmuka dan backend.

## 🧠 Metode dan Alur Analisis

Secara umum, proses analisis pada proyek ini terdiri dari tahapan
berikut.

### 1. Pengumpulan dan Pemuatan Dataset

Data opini dimuat dari file `dataset_sentimen_sawit_papua_final.csv`.
Dataset yang digunakan dalam proses pelatihan perlu memiliki kolom:

  Kolom     Keterangan
  --------- ---------------------------------------------------------
  `text`    Teks opini atau pernyataan
  `label`   Label sentimen: `setuju`, `tidak setuju`, atau `netral`

### 2. Preprocessing Teks

Sebelum digunakan oleh model, teks melalui beberapa tahap pemrosesan:

1.  **Case folding** --- mengubah seluruh huruf menjadi huruf kecil.
2.  **Normalisasi emoji** --- mengubah emoji tertentu menjadi
    representasi kata.
3.  **Cleansing** --- menghapus URL, mention, angka, tanda baca, dan
    karakter yang tidak diperlukan.
4.  **Normalisasi slang** --- mengubah kata tidak baku menjadi bentuk
    yang lebih standar.
5.  **Pengurangan karakter berulang** --- menormalkan penulisan
    berulang, misalnya `sawittt` menjadi `sawit`.
6.  **Stopword removal** --- menghapus kata-kata umum yang ditentukan
    dalam daftar stopword proyek.

### 3. Ekstraksi Fitur TF-IDF

Teks yang telah dibersihkan diubah menjadi representasi numerik
menggunakan **Term Frequency--Inverse Document Frequency (TF-IDF)**.
Implementasi menggunakan kombinasi unigram dan bigram
(`ngram_range=(1, 2)`) agar model dapat mempertimbangkan kata tunggal
maupun pasangan kata.

### 4. Pelatihan Model

Proyek ini menggunakan dua algoritma klasifikasi:

-   **Linear Support Vector Machine (SVM):** menggunakan `LinearSVC`
    dengan `class_weight='balanced'`, kemudian dikalibrasi menggunakan
    `CalibratedClassifierCV` agar dapat menghasilkan probabilitas
    prediksi.
-   **Multinomial Naive Bayes:** digunakan sebagai model pembanding
    untuk klasifikasi teks.

### 5. Prediksi Sentimen

Teks masukan pengguna diproses dengan tahapan preprocessing dan TF-IDF
yang sama, kemudian diklasifikasikan menggunakan model yang dipilih.
Aplikasi menampilkan kategori sentimen dan probabilitas prediksi untuk
setiap kelas.

### 6. Penyajian Hasil

Hasil analisis dikirimkan oleh backend Flask dalam format JSON untuk
ditampilkan pada antarmuka aplikasi.

## 🛠️ Teknologi yang Digunakan

  Teknologi          Kegunaan
  ------------------ ----------------------------------------
  Python             Bahasa pemrograman utama
  Flask              Framework backend dan penyedia API
  Pandas             Membaca dan mengolah dataset
  NumPy              Mendukung operasi numerik
  Scikit-learn       TF-IDF dan algoritma machine learning
  Joblib             Menyimpan dan memuat model
  Jupyter Notebook   Eksplorasi dan eksperimen analisis NLP
  HTML               Membangun antarmuka aplikasi

## 📁 Struktur Proyek

``` text
Analisis-Sentimen-Sawit/
│
├── models/
│   ├── sentiment_model.pkl
│   ├── sentiment_model_nb.pkl
│   ├── tfidf_vectorizer.pkl
│   └── label_classes.pkl
│
├── templates/
│   └── index.html
│
├── 02_sentimen_sawit_papua_nlp.ipynb
├── app.py
├── dataset_sentimen_sawit_papua_final.csv
├── index.html
├── requirements.txt
└── train_model.py
```

**Keterangan:** Struktur di atas merangkum file utama repository dan
artefak model yang digunakan atau dihasilkan oleh proses pelatihan.
Lokasi `index.html` dapat berada di folder `templates/` atau direktori
utama, sesuai konfigurasi aplikasi.

## 💻 Persyaratan Sistem

Pastikan perangkat telah memiliki:

-   Python 3.9 atau versi yang kompatibel dengan dependensi proyek.
-   pip (Python package installer).
-   Git (untuk mengkloning repository).

## 🚀 Instalasi dan Menjalankan Aplikasi

Ikuti langkah-langkah berikut untuk menjalankan SAWIT PAPUA AI di
komputer lokal.

### 1. Clone Repository

``` bash
git clone https://github.com/chintiaandanalestari27-hash/Analisis-Sentimen-Sawit.git
```

Masuk ke direktori proyek:

``` bash
cd Analisis-Sentimen-Sawit
```

### 2. Buat Virtual Environment

``` bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows:**

``` bash
venv\Scripts\activate
```

**Linux/macOS:**

``` bash
source venv/bin/activate
```

### 3. Instal Dependensi

``` bash
pip install -r requirements.txt
```

Dependensi utama yang digunakan:

``` text
flask>=3.0.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
joblib>=1.3.0
```

### 4. Jalankan Aplikasi

Pastikan file dataset tersedia di direktori utama proyek. Kemudian
jalankan:

``` bash
python app.py
```

Saat aplikasi berhasil dijalankan, buka browser dan akses:

``` text
http://127.0.0.1:5000
```

**Catatan:** Pada saat aplikasi diinisialisasi, model akan dimuat dari
folder `models/`. Jika file model utama atau TF-IDF vectorizer belum
tersedia, aplikasi akan menjalankan proses pelatihan otomatis
menggunakan dataset.

## 🔌 Penggunaan API

Aplikasi menyediakan endpoint berikut.

### 1. Analisis Sentimen

**Endpoint:**

``` http
POST /api/analyze
```

**Request Body (JSON):**

``` json
{
  "text": "Penanaman kelapa sawit dapat membuka lapangan pekerjaan bagi masyarakat Papua.",
  "model": "svm"
}
```

Parameter:

  Parameter   Keterangan
  ----------- ---------------------------------------
  `text`      Teks opini yang akan dianalisis
  `model`     Model yang digunakan: `svm` atau `nb`

Jika parameter model tidak diberikan, aplikasi menggunakan model SVM
sebagai pilihan default.

**Contoh respons berhasil:**

``` json
{
  "status": "success",
  "original_text": "Teks opini yang dianalisis",
  "cleaned_text": "teks opini dianalisis",
  "model_used": "Linear SVM (Calibrated)",
  "label": "setuju",
  "sentiment": "Setuju",
  "confidence": 85.5,
  "probabilities": {
    "setuju": 85.5,
    "netral": 10.0,
    "tidak_setuju": 4.5
  }
}
```

*Angka pada contoh respons hanya ilustrasi, bukan hasil pengujian
aktual.*

### 2. Status Sistem

**Endpoint:**

``` http
GET /api/status
```

Endpoint ini digunakan untuk memeriksa status backend serta ketersediaan
model dan TF-IDF vectorizer.

## 🏷️ Kategori Sentimen

  -----------------------------------------------------------------------
  Kategori                            Penjelasan
  ----------------------------------- -----------------------------------
  **Setuju**                          Opini yang menunjukkan dukungan
                                      terhadap penanaman kelapa sawit di
                                      Papua, misalnya terkait peluang
                                      kerja dan pertumbuhan ekonomi.

  **Tidak Setuju**                    Opini yang menunjukkan penolakan
                                      atau kritik, misalnya terkait hutan
                                      adat, hak ulayat, deforestasi, dan
                                      lingkungan.

  **Netral**                          Opini yang bersifat informatif atau
                                      tidak menunjukkan dukungan maupun
                                      penolakan secara jelas.
  -----------------------------------------------------------------------

## 📝 Catatan

-   Pastikan dataset memiliki kolom `text` dan `label` serta label
    sesuai dengan tiga kategori yang digunakan model.
-   Jangan mengubah tahapan preprocessing pada data prediksi tanpa
    menyesuaikannya dengan proses pelatihan model.
-   File model hasil pelatihan disimpan dalam folder `models/`.
-   Nilai probabilitas merupakan keluaran model dan bukan jaminan bahwa
    prediksi selalu benar.
-   Notebook digunakan untuk melihat proses eksplorasi dan eksperimen
    analisis, sedangkan `app.py` menjalankan aplikasi web.

------------------------------------------------------------------------

**Repository:**
[Analisis-Sentimen-Sawit](https://github.com/chintiaandanalestari27-hash/Analisis-Sentimen-Sawit)

Dikembangkan sebagai proyek analisis sentimen opini masyarakat terhadap
penanaman kelapa sawit di Papua.
