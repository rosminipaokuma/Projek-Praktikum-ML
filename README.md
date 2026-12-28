# Analisis Sentimen Ulasan Aplikasi Spotify Indonesia Menggunakan BiLSTM dan IndoBERT dengan Explainable AI (LIME)

## 1. Deskripsi Proyek

Proyek ini merupakan implementasi analisis sentimen terhadap ulasan pengguna aplikasi Spotify di Indonesia yang berasal dari Google Play Store.

Penelitian ini bertujuan untuk mengklasifikasikan ulasan pengguna ke dalam tiga kategori sentimen, yaitu:

- **Negatif**: Ulasan yang menunjukkan ketidakpuasan atau pengalaman buruk pengguna.
- **Netral**: Ulasan yang tidak menunjukkan kecenderungan sentimen positif maupun negatif.
- **Positif**: Ulasan yang menunjukkan kepuasan atau pengalaman baik pengguna.

Dalam proyek ini digunakan dua pendekatan deep learning, yaitu **Bidirectional Long Short-Term Memory (BiLSTM)** dan **IndoBERT**. Kedua model dibandingkan untuk mengetahui performanya dalam melakukan klasifikasi sentimen berbahasa Indonesia.

Selain itu, digunakan metode **Explainable AI (XAI) dengan LIME** untuk membantu menjelaskan kontribusi kata-kata dalam menghasilkan prediksi sentimen.

## 2. Tujuan Proyek

Tujuan dari proyek ini adalah:

1. Melakukan analisis sentimen terhadap ulasan aplikasi Spotify Indonesia.
2. Membangun model klasifikasi sentimen menggunakan BiLSTM.
3. Membangun model klasifikasi sentimen menggunakan IndoBERT.
4. Membandingkan performa kedua model berdasarkan hasil evaluasi.
5. Menggunakan LIME untuk menjelaskan hasil prediksi model.
6. Mengimplementasikan model ke dalam aplikasi berbasis Streamlit.

## 3. Dataset

Dataset yang digunakan merupakan kumpulan ulasan aplikasi Spotify dari Google Play Store.

**Sumber dataset:**

[Kaggle - Spotify Reviews Indonesia Google Play Store](https://www.kaggle.com/datasets/pandaa12/spotify-reviews-indonesia-google-play-store/data)

Dataset digunakan untuk proses preprocessing, pelatihan model, pengujian, dan evaluasi klasifikasi sentimen.

## 4. Kategori Sentimen

Penelitian ini menggunakan tiga kelas sentimen:

| Label | Kategori |
|---|---|
| 0 | Negatif |
| 1 | Netral |
| 2 | Positif |

## 5. Metode dan Teknologi

### 5.1 BiLSTM

Bidirectional Long Short-Term Memory (BiLSTM) merupakan arsitektur deep learning yang memproses urutan teks dari dua arah, yaitu maju dan mundur.

Model ini digunakan untuk mempelajari konteks kata dalam ulasan pengguna sehingga dapat melakukan klasifikasi sentimen.

### 5.2 IndoBERT

IndoBERT merupakan model bahasa berbasis Transformer yang telah dilatih menggunakan korpus bahasa Indonesia.

Model yang digunakan:

`indobenchmark/indobert-base-p1`

IndoBERT digunakan untuk memahami konteks kalimat dalam ulasan berbahasa Indonesia dan mengklasifikasikannya ke dalam tiga kategori sentimen.

### 5.3 Explainable AI (LIME)

LIME (Local Interpretable Model-agnostic Explanations) digunakan untuk memberikan penjelasan terhadap prediksi model pada sebuah ulasan.

LIME membantu menunjukkan kata-kata yang berkontribusi terhadap hasil prediksi sentimen.

### 5.4 Teknologi yang Digunakan

- Python
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- LIME
- Pandas
- NumPy
- Streamlit
- Matplotlib
- Seaborn

## 6. Struktur Folder Proyek

```text
Projek-Praktikum-ML/
│
├── model_bilstm_spotify/
│   ├── bilstm_spotify.keras
│   └── tokenizer_bilstm.pkl
│
├── model_indobert_spotify/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
│
├── screenshots/
│   ├── confusion_matrix_bilstm.webp.png
│   ├── confusion_matrix_indobert.webp.png
│   ├── grafik_accuracy_loss_bilstm.webp.png
│   ├── grafik_accuracy_loss_indobert.webp.png
│   ├── perbandingan_performa_bilstm_indobert.webp.png
│   └── xai_lime_indobert_spotify.webp.png
│
├── app.py
├── config.json
├── preprocessing.py
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

## 7. Instalasi dan Menjalankan Proyek

### 7.1 Clone Repository

```bash
git clone https://github.com/rosminipaokuma/Projek-Praktikum-ML.git
cd Projek-Praktikum-ML
```

### 7.2 Instalasi Git LFS

Git LFS digunakan untuk mengelola file model berukuran besar, khususnya `model.safetensors`.

Pastikan Git LFS sudah terpasang, kemudian jalankan:

```bash
git lfs install
git lfs pull
```

### 7.3 Membuat Virtual Environment

Untuk Windows:

```bash
python -m venv venv
```

Aktifkan virtual environment:

```bash
venv\Scripts\activate
```

### 7.4 Instalasi Dependencies

```bash
pip install -r requirements.txt
```

### 7.5 Menjalankan Aplikasi

Jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Aplikasi akan terbuka melalui browser.

## 8. Hasil Visualisasi dan Evaluasi Model

Bagian ini menampilkan hasil pelatihan dan evaluasi model BiLSTM serta IndoBERT.

### 8.1 Grafik Accuracy dan Loss BiLSTM

Grafik berikut menunjukkan perubahan akurasi dan loss model BiLSTM selama proses training dan validation.

![Grafik Accuracy dan Loss BiLSTM](screenshots/grafik_accuracy_loss_bilstm.webp.png)

### 8.2 Grafik Accuracy dan Loss IndoBERT

Grafik berikut menunjukkan perubahan akurasi dan loss model IndoBERT selama proses pelatihan dan validasi.

![Grafik Accuracy dan Loss IndoBERT](screenshots/grafik_accuracy_loss_indobert.webp.png)

### 8.3 Confusion Matrix BiLSTM

Confusion Matrix digunakan untuk melihat hasil klasifikasi model BiLSTM pada setiap kategori sentimen.

![Confusion Matrix BiLSTM](screenshots/confusion_matrix_bilstm.webp.png)

### 8.4 Confusion Matrix IndoBERT

Confusion Matrix digunakan untuk melihat hasil klasifikasi model IndoBERT pada setiap kategori sentimen.

![Confusion Matrix IndoBERT](screenshots/confusion_matrix_indobert.webp.png)

### 8.5 Perbandingan Performa BiLSTM dan IndoBERT

Visualisasi berikut menunjukkan perbandingan performa kedua model berdasarkan metrik evaluasi.

![Perbandingan Performa BiLSTM dan IndoBERT](screenshots/perbandingan_performa_bilstm_indobert.webp.png)

### 8.6 Explainable AI Menggunakan LIME

LIME digunakan untuk menjelaskan kontribusi kata-kata dalam sebuah prediksi sentimen oleh model IndoBERT.

![Explainable AI LIME IndoBERT](screenshots/xai_lime_indobert_spotify.webp.png)

## 9. Hasil Evaluasi dan Perbandingan Model

Evaluasi model dilakukan menggunakan lima metrik, yaitu Accuracy, Precision Macro, Recall Macro, F1 Macro, dan F1 Weighted.

### 9.1 Tabel Perbandingan Hasil Evaluasi

| Model | Accuracy | Precision Macro | Recall Macro | F1 Macro | F1 Weighted |
|---|---:|---:|---:|---:|---:|
| **BiLSTM** | 0.7901 | 0.6285 | 0.6732 | 0.6316 | 0.8167 |
| **IndoBERT** | **0.8455** | **0.6539** | **0.6821** | **0.6654** | **0.8533** |

### 9.2 Analisis Hasil Evaluasi

Berdasarkan hasil evaluasi, model IndoBERT memperoleh nilai lebih tinggi dibandingkan BiLSTM pada seluruh metrik yang digunakan.

Penjelasan hasil evaluasi:

1. **Accuracy:** IndoBERT memperoleh accuracy sebesar 0.8455, sedangkan BiLSTM memperoleh 0.7901. Hal ini menunjukkan bahwa IndoBERT memiliki proporsi prediksi benar yang lebih tinggi pada data evaluasi.
2. **Precision Macro:** IndoBERT memperoleh 0.6539, sedangkan BiLSTM memperoleh 0.6285.
3. **Recall Macro:** IndoBERT memperoleh 0.6821, sedangkan BiLSTM memperoleh 0.6732.
4. **F1 Macro:** IndoBERT memperoleh 0.6654, sedangkan BiLSTM memperoleh 0.6316.
5. **F1 Weighted:** IndoBERT memperoleh 0.8533, sedangkan BiLSTM memperoleh 0.8167.

Secara keseluruhan, berdasarkan nilai metrik yang diperoleh, IndoBERT menunjukkan performa evaluasi yang lebih baik dibandingkan BiLSTM pada eksperimen ini.

## 10. Aplikasi Streamlit

Proyek ini diimplementasikan dalam aplikasi berbasis Streamlit yang memungkinkan pengguna memasukkan ulasan Spotify untuk dianalisis.

Fitur aplikasi meliputi:

1. Input teks ulasan Spotify.
2. Prediksi sentimen menggunakan model BiLSTM.
3. Prediksi sentimen menggunakan model IndoBERT.
4. Menampilkan probabilitas setiap kategori sentimen.
5. Membandingkan hasil prediksi kedua model.
6. Menampilkan penjelasan prediksi menggunakan LIME.

**Link aplikasi:** Akan ditambahkan setelah deployment.

## 11. Kesimpulan

Proyek ini menerapkan dua pendekatan deep learning, yaitu BiLSTM dan IndoBERT, untuk melakukan analisis sentimen terhadap ulasan aplikasi Spotify berbahasa Indonesia.

Berdasarkan hasil evaluasi, IndoBERT memperoleh nilai Accuracy sebesar 0.8455 dan F1 Macro sebesar 0.6654. Sementara itu, BiLSTM memperoleh Accuracy sebesar 0.7901 dan F1 Macro sebesar 0.6316.

Hasil tersebut menunjukkan bahwa IndoBERT memberikan performa evaluasi yang lebih baik dibandingkan BiLSTM pada eksperimen ini.

Penggunaan LIME juga membantu memberikan penjelasan terhadap prediksi model sehingga hasil klasifikasi lebih mudah dipahami.

## 12. Repository GitHub

Source code dan file pendukung proyek dapat diakses melalui repository berikut:

[GitHub - Projek-Praktikum-ML](https://github.com/rosminipaokuma/Projek-Praktikum-ML)

---

**Proyek UAS Machine Learning**

Analisis Sentimen Ulasan Aplikasi Spotify Indonesia Menggunakan BiLSTM dan IndoBERT dengan Explainable AI (LIME).