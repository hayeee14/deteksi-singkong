import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from predict import predict  # berasal dari folder paket_web_app (Cell 13)

st.set_page_config(page_title="Deteksi Penyakit Daun Singkong", page_icon="🌿", layout="centered")

INFO = {
    "Cassava___bacterial_blight": {
        "nama": "Bacterial Blight (Hawar Bakteri)", "warna": "#c2410c",
        "ciri": "Bercak bersudut seperti basah, daun layu dan mengering.",
        "saran": ["Gunakan stek dari tanaman sehat", "Buang bagian atau tanaman yang terinfeksi",
                  "Bersihkan alat potong dan lakukan rotasi tanaman"]},
    "Cassava___brown_streak_disease": {
        "nama": "Brown Streak Disease (Bercak Cokelat)", "warna": "#92400e",
        "ciri": "Daun menguning di sekitar tulang daun; bisa disertai garis cokelat pada batang.",
        "saran": ["Cabut dan musnahkan tanaman sakit", "Pakai stek bebas penyakit",
                  "Kendalikan kutu kebul sebagai pembawa virus"]},
    "Cassava___green_mottle": {
        "nama": "Green Mottle (Belang Hijau)", "warna": "#a16207",
        "ciri": "Belang atau bintik kekuningan pada daun, kadang daun berubah bentuk.",
        "saran": ["Pisahkan tanaman yang bergejala", "Jangan ambil stek dari tanaman tersebut",
                  "Pantau tanaman di sekitarnya"]},
    "Cassava___healthy": {
        "nama": "Daun Sehat", "warna": "#15803d",
        "ciri": "Model tidak menemukan pola penyakit yang dikenalnya.",
        "saran": ["Lanjutkan pemantauan rutin", "Jaga kebersihan lahan"]},
    "Cassava___mosaic_disease": {
        "nama": "Mosaic Disease (Mosaik)", "warna": "#b91c1c",
        "ciri": "Pola mosaik kuning-hijau, daun keriting atau mengecil.",
        "saran": ["Tanam varietas tahan", "Cabut tanaman yang terinfeksi",
                  "Kendalikan kutu kebul"]},
}

st.markdown("""
<style>
.stApp {background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 45%);}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h3 {color: #1f2937;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 760px; padding-top: 2.5rem;}
.hero {background: linear-gradient(135deg, #065f46, #16a34a); border-radius: 20px;
       padding: 30px 28px; margin-bottom: 18px; box-shadow: 0 10px 25px rgba(6,95,70,.22);}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0; padding: 0;}
.stApp .hero p {color: #d1fae5; margin: 8px 0 0;}
.hasil {background: #fff; border-radius: 16px; padding: 20px 22px; margin: 6px 0 16px;
        border-left: 8px solid var(--w); box-shadow: 0 4px 16px rgba(0,0,0,.07);}
.hasil .judul {font-size: 1.45rem; font-weight: 700; color: var(--w);}
.bar {margin: 10px 0;}
.bar .label {display: flex; justify-content: space-between; font-size: .92rem;}
.bar .jalur {background: #e5e7eb; border-radius: 99px; height: 9px; overflow: hidden;}
.bar .isi {height: 100%; border-radius: 99px;}
[data-testid="stFileUploaderDropzone"] {background: #fff; border: 2px dashed #16a34a; border-radius: 14px;}
[data-testid="stFileUploaderDropzone"] * {color: #065f46;}
[data-testid="stFileUploaderDropzone"] button {background: #ecfdf5; border-color: #16a34a;}
[data-testid="stImage"] img {border-radius: 16px;}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] * {color: #065f46;}
</style>
<div class="hero">
  <h1>🌿 Deteksi Penyakit Daun Singkong</h1>
  <p>Unggah foto daun, lalu model EfficientNetB0 akan mengenali kondisinya.</p>
</div>
""", unsafe_allow_html=True)

tab_deteksi, tab_tentang = st.tabs(["🔍 Deteksi", "📊 Tentang Model"])

with tab_deteksi:
    file = st.file_uploader("Unggah foto daun singkong", type=["jpg", "jpeg", "png"])
    if not file:
        st.info("Tips: foto satu daun dari dekat, cukup terang, dan tidak buram.")
    else:
        gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        kiri, kanan = st.columns([1, 1.25], gap="medium")
        kiri.image(gambar, width="stretch")

        with st.spinner("Menganalisis..."):
            kelas, yakin, semua = predict(np.array(gambar))
        info = INFO[kelas]

        with kanan:
            st.markdown(
                f'<div class="hasil" style="--w:{info["warna"]}">'
                f'<div>Hasil deteksi</div><div class="judul">{info["nama"]}</div>'
                f'<div>Probabilitas: <b>{yakin:.1%}</b></div></div>',
                unsafe_allow_html=True)
            if yakin < 0.6:
                st.warning("Model kurang yakin. Coba foto yang lebih dekat dan terang.")

        st.subheader("Penjelasan")
        st.write(info["ciri"])
        st.markdown("\n".join(f"- {s}" for s in info["saran"]))
        st.caption("Hasil ini perkiraan model. Untuk keputusan di lahan, konsultasikan dengan penyuluh pertanian.")

        st.subheader("Probabilitas semua kelas")
        baris = "".join(
            f'<div class="bar"><div class="label"><span>{INFO[k]["nama"]}</span><span>{p:.1%}</span></div>'
            f'<div class="jalur"><div class="isi" style="width:{p*100:.1f}%;background:{INFO[k]["warna"]}">'
            f'</div></div></div>'
            for k, p in sorted(semua.items(), key=lambda x: -x[1]))
        st.markdown(baris, unsafe_allow_html=True)

with tab_tentang:
    st.write("EfficientNetB0 (transfer learning), input 300×300 piksel, 5 kelas.")
    a, b, c = st.columns(3)
    a.metric("Akurasi data uji", "85,2%")
    b.metric("Macro F1", "0,750")
    c.metric("Gambar uji", "3.196")
    st.markdown("\n".join(f"- {v['nama']}" for v in INFO.values()))
    st.caption("Model hanya mengenal kelas di atas, sehingga foto selain daun singkong "
               "tetap akan diberi salah satu label.")
