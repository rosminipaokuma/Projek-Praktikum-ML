
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer
from preprocessing import cleaning_text


# =====================================================
# 1. KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Spotify Sentiment AI",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

BILSTM_DIR = BASE_DIR / "model_bilstm_spotify"
BERT_DIR = BASE_DIR / "model_indobert_spotify"

with open(BASE_DIR / "config.json", "r", encoding="utf-8") as file:
    config = json.load(file)

CLASS_NAMES = config["class_names"]
MAXLEN = config["maxlen"]
BERT_MAX_LENGTH = config["bert_max_length"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# 2. DESAIN CSS
# =====================================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background:
        radial-gradient(ellipse at top left, #173d2b 0%, transparent 35%),
        linear-gradient(135deg, #080d0a 0%, #101813 55%, #07110b 100%);
    color: #ffffff;
}

/* Area utama */
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #101914;
    border-right: 1px solid #263d2e;
}

/* Judul utama */
.hero-title {
    font-size: 43px;
    font-weight: 850;
    line-height: 1.15;
    color: #ffffff;
    margin-bottom: 10px;
}

.hero-title span {
    color: #1ed760;
}

.hero-subtitle {
    font-size: 16px;
    color: #b4c5b9;
    line-height: 1.7;
}

/* Label kecil */
.eyebrow {
    color: #1ed760;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 12px;
}

/* Kartu */
.custom-card {
    background: linear-gradient(145deg, #17231b, #101813);
    border: 1px solid #2b4634;
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 15px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.20);
}

.custom-card h3 {
    color: #ffffff;
    margin-top: 0;
    font-size: 19px;
}

.custom-card p {
    color: #a9b9ae;
    line-height: 1.6;
    font-size: 14px;
}

/* Angka statistik */
.stat-number {
    font-size: 30px;
    font-weight: 800;
    color: #1ed760;
}

.stat-label {
    color: #aab9ae;
    font-size: 13px;
}

/* Hasil sentimen */
.sentiment-result {
    background: linear-gradient(135deg, #173c27, #11251a);
    border: 1px solid #1ed760;
    border-radius: 18px;
    padding: 23px;
    text-align: center;
    margin-bottom: 15px;
}

.sentiment-result .label {
    font-size: 13px;
    color: #b8cbbd;
}

.sentiment-result .value {
    color: #1ed760;
    font-size: 29px;
    font-weight: 850;
    margin-top: 8px;
}

/* Tombol */
.stButton > button {
    background: #1ed760;
    color: #07130b;
    border: none;
    border-radius: 12px;
    font-weight: 800;
    min-height: 48px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1fef6c;
    color: #07130b;
    border: none;
    transform: translateY(-2px);
}

/* Text area */
.stTextArea textarea {
    background: #121e16 !important;
    color: white !important;
    border: 1px solid #355440 !important;
    border-radius: 13px !important;
}

/* Select box */
div[data-baseweb="select"] > div {
    background: #142019;
    border-color: #355440;
    border-radius: 10px;
}

/* Tab */
button[data-baseweb="tab"] {
    color: #b6c8ba;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #1ed760;
}

/* Garis */
hr {
    border-color: #294333;
}

/* Footer */
.footer {
    text-align: center;
    color: #82968a;
    font-size: 12px;
    padding: 25px 0 5px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL
# =====================================================

@st.cache_resource
def load_models():

    bilstm_model = load_model(
        BILSTM_DIR / "bilstm_spotify.keras"
    )

    with open(
        BILSTM_DIR / "tokenizer_bilstm.pkl",
        "rb"
    ) as file:
        bilstm_tokenizer = pickle.load(file)

    bert_tokenizer = AutoTokenizer.from_pretrained(
        str(BERT_DIR),
        local_files_only=True
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        str(BERT_DIR),
        local_files_only=True
    )

    bert_model.to(DEVICE)
    bert_model.eval()

    return (
        bilstm_model,
        bilstm_tokenizer,
        bert_tokenizer,
        bert_model
    )


# =====================================================
# 4. PREDIKSI BILSTM
# =====================================================

def predict_bilstm(texts, model, tokenizer):

    cleaned_texts = [
        cleaning_text(text) for text in texts
    ]

    sequences = tokenizer.texts_to_sequences(cleaned_texts)

    padded = pad_sequences(
        sequences,
        maxlen=MAXLEN
    )

    predictions = model.predict(
        padded,
        verbose=0
    )

    predictions = np.asarray(predictions)

    if (
        np.any(predictions < 0)
        or not np.allclose(
            predictions.sum(axis=1),
            1,
            atol=0.01
        )
    ):
        predictions = np.exp(
            predictions - predictions.max(axis=1, keepdims=True)
        )

        predictions = predictions / predictions.sum(
            axis=1,
            keepdims=True
        )

    return predictions


# =====================================================
# 5. PREDIKSI INDOBERT
# =====================================================

def predict_bert(texts, tokenizer, model):

    cleaned_texts = [
        cleaning_text(text) for text in texts
    ]

    inputs = tokenizer(
        cleaned_texts,
        padding=True,
        truncation=True,
        max_length=BERT_MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    return probabilities.cpu().numpy()


# =====================================================
# 6. KOMPONEN HASIL PREDIKSI
# =====================================================

def show_prediction(title, probabilities):

    predicted_index = int(np.argmax(probabilities))
    predicted_label = CLASS_NAMES[predicted_index]

    st.markdown(
        f"""
        <div class="sentiment-result">
            <div class="label">{title}</div>
            <div class="value">{predicted_label}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Probabilitas Sentimen**")

    for label, probability in zip(CLASS_NAMES, probabilities):

        percentage = float(probability) * 100

        st.markdown(
            f"<div style='display:flex;justify-content:space-between;"
            f"color:#d5e2d8;font-size:13px;margin-top:10px;'>"
            f"<span>{label}</span><b>{percentage:.2f}%</b></div>",
            unsafe_allow_html=True
        )

        st.progress(
            float(np.clip(probability, 0, 1))
        )

    return predicted_index


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        "<h1 style='color:#1ed760;'>🎵 Spotify AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Tentang Aplikasi")

    st.write(
        "Aplikasi ini digunakan untuk menganalisis "
        "sentimen ulasan pengguna Spotify Indonesia."
    )

    st.markdown("### Model Machine Learning")

    st.markdown("""
    <div class="custom-card">
        <h3>🧠 BiLSTM</h3>
        <p>Menganalisis pola dan urutan kata dalam teks ulasan.</p>
    </div>
    <div class="custom-card">
        <h3>🤖 IndoBERT</h3>
        <p>Memahami konteks bahasa Indonesia melalui model Transformer.</p>
    </div>
    <div class="custom-card">
        <h3>💡 LIME</h3>
        <p>Menjelaskan kontribusi kata terhadap hasil prediksi model.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption("Final Exam • Machine Learning")

    st.caption(
        "Device: " + ("GPU" if DEVICE.type == "cuda" else "CPU")
    )


# =====================================================
# 8. HEADER UTAMA
# =====================================================

st.markdown(
    """
    <div class="eyebrow">MACHINE LEARNING • SENTIMENT ANALYSIS</div>
    <div class="hero-title">
        Discover the Mood<br>
        of <span>Spotify Reviews.</span>
    </div>
    <div class="hero-subtitle">
        Analisis sentimen ulasan aplikasi Spotify Indonesia
        menggunakan BiLSTM, IndoBERT, dan Explainable AI (LIME).
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

# Statistik ringkas
stat1, stat2, stat3 = st.columns(3)

with stat1:
    st.markdown(
        """
        <div class="custom-card">
            <div class="stat-number">02</div>
            <div class="stat-label">Model Deep Learning</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with stat2:
    st.markdown(
        """
        <div class="custom-card">
            <div class="stat-number">03</div>
            <div class="stat-label">Kategori Sentimen</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with stat3:
    st.markdown(
        """
        <div class="custom-card">
            <div class="stat-number">LIME</div>
            <div class="stat-label">Explainable AI</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 9. INPUT ULASAN
# =====================================================

st.markdown("## 🎧 Analisis Ulasan Spotify")

st.markdown(
    '<div class="hero-subtitle">Masukkan ulasan pengguna untuk mengetahui '
    'apakah sentimennya negatif, netral, atau positif.</div>',
    unsafe_allow_html=True
)

review = st.text_area(
    "Tulis ulasan di bawah ini:",
    placeholder=(
        "Contoh: Spotify sangat bagus, koleksi lagunya lengkap, "
        "tetapi terkadang aplikasi sering mengalami error..."
    ),
    height=145,
    key="review_input"
)

col_button, col_reset = st.columns([3, 1])

with col_button:

    analyze_button = st.button(
        "🔍  ANALISIS SENTIMEN",
        use_container_width=True
    )

with col_reset:

    reset_button = st.button(
        "↻ Reset",
        use_container_width=True
    )

if reset_button:

    st.session_state.pop("analysis_result", None)
    st.session_state["review_input"] = ""
    st.rerun()


# =====================================================
# 10. PROSES ANALISIS
# =====================================================

if analyze_button:

    if not review.strip():

        st.warning("Masukkan ulasan terlebih dahulu.")

    else:

        try:

            with st.spinner("Sedang memproses ulasan dengan AI..."):

                (
                    bilstm_model,
                    bilstm_tokenizer,
                    bert_tokenizer,
                    bert_model
                ) = load_models()

                bilstm_prob = predict_bilstm(
                    [review],
                    bilstm_model,
                    bilstm_tokenizer
                )[0]

                bert_prob = predict_bert(
                    [review],
                    bert_tokenizer,
                    bert_model
                )[0]

                st.session_state["analysis_result"] = {
                    "review": review,
                    "bilstm_prob": bilstm_prob,
                    "bert_prob": bert_prob
                }

        except Exception as error:

            st.error(f"Terjadi kesalahan: {error}")
            st.exception(error)


# =====================================================
# 11. MENAMPILKAN HASIL
# =====================================================

if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    current_review = result["review"]
    bilstm_prob = result["bilstm_prob"]
    bert_prob = result["bert_prob"]

    bilstm_label = int(np.argmax(bilstm_prob))
    bert_label = int(np.argmax(bert_prob))

    st.markdown("---")
    st.markdown("## 📊 Hasil Analisis Sentimen")

    st.markdown(
        f"""
        <div class="custom-card">
            <p style="color:#1ed760;font-weight:700;">ULASAN YANG DIANALISIS</p>
            <p style="font-size:16px;color:white;">"{current_review}"</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            '<div class="custom-card"><h3>🧠 Model BiLSTM</h3>',
            unsafe_allow_html=True
        )

        show_prediction(
            "Hasil Prediksi BiLSTM",
            bilstm_prob
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:

        st.markdown(
            '<div class="custom-card"><h3>🤖 Model IndoBERT</h3>',
            unsafe_allow_html=True
        )

        show_prediction(
            "Hasil Prediksi IndoBERT",
            bert_prob
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # =================================================
    # 12. PERBANDINGAN
    # =================================================

    st.markdown("---")
    st.markdown("## ⚖️ Perbandingan Model")

    compare1, compare2 = st.columns(2)

    with compare1:

        st.markdown(
            f"""
            <div class="custom-card">
                <p>BiLSTM</p>
                <div class="stat-number">{CLASS_NAMES[bilstm_label]}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with compare2:

        st.markdown(
            f"""
            <div class="custom-card">
                <p>IndoBERT</p>
                <div class="stat-number">{CLASS_NAMES[bert_label]}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if bilstm_label == bert_label:

        st.success(
            "✓ Kedua model menghasilkan kategori sentimen yang sama."
        )

    else:

        st.info(
            "Kedua model menghasilkan kategori sentimen yang berbeda."
        )

    comparison_df = pd.DataFrame({
        "Model": ["BiLSTM", "IndoBERT"],
        "Prediksi": [
            CLASS_NAMES[bilstm_label],
            CLASS_NAMES[bert_label]
        ]
    })

    st.dataframe(
        comparison_df,
        hide_index=True,
        use_container_width=True
    )

    # =================================================
    # 13. LIME
    # =================================================

    st.markdown("---")
    st.markdown("## 💡 Explainable AI — LIME")

    st.markdown(
        """
        <div class="custom-card">
            <h3>Bagaimana AI mengambil keputusan?</h3>
            <p>
            LIME membantu menjelaskan kata-kata yang berkontribusi
            terhadap prediksi sentimen. Kata dengan kontribusi positif
            mendukung kelas yang dipilih, sedangkan kontribusi negatif
            menurunkan dukungannya.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected_model = st.selectbox(
        "Pilih model untuk dijelaskan:",
        ["IndoBERT", "BiLSTM"],
        key="lime_model"
    )

    if st.button(
        "✨ JELASKAN PREDIKSI DENGAN LIME",
        use_container_width=True
    ):

        try:

            (
                bilstm_model,
                bilstm_tokenizer,
                bert_tokenizer,
                bert_model
            ) = load_models()

            with st.spinner(
                "LIME sedang mempelajari kontribusi kata..."
            ):

                if selected_model == "IndoBERT":

                    prediction_function = lambda texts: predict_bert(
                        texts,
                        bert_tokenizer,
                        bert_model
                    )

                    predicted_class = bert_label

                else:

                    prediction_function = lambda texts: predict_bilstm(
                        texts,
                        bilstm_model,
                        bilstm_tokenizer
                    )

                    predicted_class = bilstm_label

                explainer = LimeTextExplainer(
                    class_names=CLASS_NAMES
                )

                explanation = explainer.explain_instance(
                    current_review,
                    prediction_function,
                    num_features=10,
                    num_samples=300
                )

                st.session_state["lime_result"] = {
                    "explanation": explanation,
                    "predicted_class": predicted_class,
                    "selected_model": selected_model
                }

        except Exception as error:

            st.error(f"Gagal menjalankan LIME: {error}")
            st.exception(error)

    if "lime_result" in st.session_state:

        lime_result = st.session_state["lime_result"]

        explanation = lime_result["explanation"]
        predicted_class = lime_result["predicted_class"]
        lime_model = lime_result["selected_model"]

        st.success(
            f"Penjelasan LIME untuk model {lime_model}: "
            f"{CLASS_NAMES[predicted_class]}"
        )

        figure = explanation.as_pyplot_figure(
            label=predicted_class
        )

        figure.set_facecolor("#101914")

        st.pyplot(
            figure,
            use_container_width=True
        )

        plt.close(figure)

        lime_data = explanation.as_list(
            label=predicted_class
        )

        lime_df = pd.DataFrame(
            lime_data,
            columns=["Kata", "Kontribusi LIME"]
        )

        st.markdown("### Detail Kontribusi Kata")

        st.dataframe(
            lime_df,
            hide_index=True,
            use_container_width=True
        )

        csv = lime_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Hasil LIME (CSV)",
            data=csv,
            file_name="hasil_lime_spotify.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        <hr>
        🎵 SPOTIFY SENTIMENT ANALYSIS<br>
        BiLSTM • IndoBERT • Explainable AI (LIME)<br>
        Final Exam — Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)