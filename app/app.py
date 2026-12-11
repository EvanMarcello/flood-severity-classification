from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Struktur folder:
# Project Deep Learning/
# ├── app.py
# └── outputs/
#     ├── best_flood_model.keras
#     └── best_model_name.txt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_flood_model.keras"
MODEL_NAME_PATH = OUTPUT_DIR / "best_model_name.txt"
IMAGE_SIZE = (128, 128)  # Samakan dengan ukuran input saat training ResNet50

# Konfigurasi Halaman
st.set_page_config(
    page_title="Klasifikasi Tingkat Banjir",
    page_icon="🌊",
    layout="centered",
)

# Custom Styling (Background gradasi halus, kartu modern, dan animasi tombol)
st.markdown(
    """
    <style>
    /* Latar belakang aplikasi gradasi lembut yang segar */
    .stApp {
        background: linear-gradient(135deg, #e0f2fe 0%, #f0fdf4 100%);
    }
    
    /* Styling Heading Utama */
    .main-title {
        color: #0369a1;
        font-weight: 800;
    }

    /* Styling Kartu Kontainer */
    .card-container {
        background-color: white;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #bae6fd;
        margin-bottom: 20px;
    }

    /* Tombol utama */
    .stButton>button {
        background-color: #0284c7;
        color: white;
        font-weight: 700;
        border-radius: 10px;
        padding: 10px 20px;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #0369a1;
        box-shadow: 0 4px 10px rgba(2, 132, 199, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Bagian Header dengan GIF Animasi Lucu & Menarik
col_title, col_gif = st.columns([3, 1], vertical_alignment="center")

with col_title:
    st.title("🌊 Klasifikasi Tingkat Keparahan Banjir")
    st.write(
        "Unggah foto kondisi banjir dan isi informasi lokasi pengambilan gambar. "
        "Model **ResNet50** akan memprediksi tingkat keparahan sebagai **Ringan** atau **Berat**."
    )

with col_gif:
    # Menggunakan GIF animasi lucu bertema air/katak/pinguin menggemaskan dari Giphy
    st.image("https://media.giphy.com/media/3oKIPnAiaMCws8nOsE/giphy.gif", width=110)

st.caption(
    "Prototipe akademik. Prediksi gambar bukan pengukuran kedalaman air dan "
    "tidak menggantikan laporan lapangan atau arahan resmi pemerintah."
)

if not MODEL_PATH.exists():
    st.error(
        "File model tidak ditemukan. Pastikan `outputs/best_flood_model.keras` "
        "berada di folder yang sama dengan app.py."
    )
    st.stop()


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


try:
    model = load_model()
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()

if MODEL_NAME_PATH.exists():
    saved_model_name = MODEL_NAME_PATH.read_text(encoding="utf-8").strip()
    if saved_model_name and saved_model_name != "ResNet50":
        st.warning(
            f"Nama model pada best_model_name.txt adalah '{saved_model_name}'. "
            "Pastikan file model yang disimpan memang ResNet50."
        )

st.divider()

# Form Input Lokasi & Unggah Foto menggunakan Kolom yang Rapi
col1, col2 = st.columns(2, gap="medium")

with col1:
    st.subheader("1. 📍 Lokasi Kejadian")
    city_name = st.text_input(
        "Kota / Kabupaten *",
        placeholder="Contoh: Depok, Yogyakarta, Makassar",
        help="Kolom teks bebas lokasi kejadian.",
    )
    province_name = st.text_input(
        "Provinsi (opsional)",
        placeholder="Contoh: Jawa Barat",
    )
    area_name = st.text_input(
        "Detail lokasi (opsional)",
        placeholder="Contoh: Kecamatan Beji, Jl. Margonda",
    )

with col2:
    st.subheader("2. 📸 Unggah Foto")
    uploaded_file = st.file_uploader(
        "Pilih gambar banjir",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

def prepare_image(pil_image):
    """Preprocessing ResNet50."""
    image = pil_image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32)
    image_array = tf.keras.applications.resnet50.preprocess_input(image_array)
    return np.expand_dims(image_array, axis=0)

if uploaded_file is not None:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        st.image(pil_image, caption="Pratinjau Foto yang akan dianalisis", use_container_width=True)
    except Exception as error:
        st.error(f"File gambar tidak dapat dibuka: {error}")
        st.stop()

st.divider()

if st.button("🚀 Jalankan Prediksi Tingkat Banjir", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.error("Silakan unggah foto banjir terlebih dahulu di bagian kanan atas.")
        st.stop()

    if not city_name or not city_name.strip():
        st.error("Masukkan nama kota / kabupaten terlebih dahulu.")
        st.stop()

    try:
        input_array = prepare_image(pil_image)
        output = np.asarray(model.predict(input_array, verbose=0)).reshape(-1)

        if output.size != 1:
            st.error("Output model tidak sesuai dengan klasifikasi biner.")
            st.stop()

        probability_heavy = float(np.clip(output[0], 0.0, 1.0))
        predicted_class = "Berat" if probability_heavy >= 0.5 else "Ringan"
        confidence = probability_heavy if predicted_class == "Berat" else 1.0 - probability_heavy
        
        location_parts = [city_name.strip()]
        if province_name.strip():
            location_parts.append(province_name.strip())
        if area_name.strip():
            location_parts.append(area_name.strip())
        full_location = ", ".join(location_parts)

        st.subheader("3. 📊 Hasil Analisis")
        st.markdown(f"**Lokasi yang dilaporkan:** {full_location}")
        st.markdown(f"**Nama file:** {uploaded_file.name}")

        if predicted_class == "Berat":
            st.error("Prediksi tingkat banjir: **BERAT** 🚨")
        else:
            st.success("Prediksi tingkat banjir: **RINGAN** ✅")

        selected_label = (
            "Persentase Prediksi Berat"
            if predicted_class == "Berat"
            else "Persentase Prediksi Ringan"
        )
        st.metric(selected_label, f"{confidence * 100:.1f}%")
        st.progress(float(confidence))
        st.caption(
            "Persentase adalah skor keluaran model, bukan jaminan akurasi di lokasi "
            "dan belum tentu merupakan probabilitas yang terkalibrasi."
        )

        if confidence < 0.60:
            st.warning(
                "Skor model untuk kelas terpilih masih rendah. Minta petugas atau "
                "pihak berwenang memeriksa kondisi sebenarnya sebelum mengambil keputusan."
            )

        st.subheader("💡 Saran Tindak Lanjut")
        if predicted_class == "Berat":
            st.error(
                f"**Prioritas pemeriksaan: {full_location}.** Hasil ini dapat dijadikan "
                "indikasi awal untuk segera memverifikasi kondisi lapangan. Pemerintah "
                "daerah dan petugas kebencanaan terkait disarankan menindaklanjuti laporan "
                "ini dengan pengecekan langsung, pemantauan ketinggian dan arus air, "
                "penyampaian informasi kepada warga, serta pertimbangan bantuan atau "
                "evakuasi sesuai hasil asesmen resmi."
            )
        else:
            st.info(
                f"**Pemantauan lokasi: {full_location}.** Walaupun model memprediksi "
                "banjir ringan, petugas dan warga tetap perlu memantau perubahan kondisi, "
                "saluran air, dan informasi cuaca. Pemerintah setempat dapat mencatat "
                "laporan ini dan melakukan pemeriksaan jika terdapat laporan warga atau "
                "kondisi lapangan memburuk."
            )

        st.warning(
            "⚠️ Jangan menentukan evakuasi atau menyimpulkan lokasi aman hanya dari prediksi "
            "aplikasi. Ikuti arahan BPBD, pemerintah setempat, dan layanan darurat. "
            "Lokasi pada hasil adalah lokasi yang dimasukkan pengguna, bukan lokasi yang "
            "dideteksi otomatis dari foto."
        )

    except Exception as error:
        st.error(f"Gagal memproses gambar: {error}")