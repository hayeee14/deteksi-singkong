import hmac
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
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


WIB = timezone(timedelta(hours=7))
KOLOM = ["Waktu", "File", "Hasil", "Probabilitas"]


@st.cache_resource
def penyimpanan():
    """Riwayat dipakai bersama semua pengunjung. Hilang jika aplikasi restart/tidur lama."""
    return {"data": [], "kunci": threading.Lock()}


def catat(nama_file, kelas, yakin):
    toko = penyimpanan()
    with toko["kunci"]:
        toko["data"].append({
            "Waktu": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S"),
            "File": nama_file, "Kelas": kelas,
            "Hasil": INFO[kelas]["nama"], "Probabilitas": round(float(yakin), 4)})


def riwayat():
    toko = penyimpanan()
    with toko["kunci"]:
        return pd.DataFrame(list(toko["data"]), columns=["Waktu", "File", "Kelas", "Hasil", "Probabilitas"])


def cek_login(user, sandi):
    try:
        akun = dict(st.secrets["akun"])
    except Exception:
        return False
    benar = akun.get(user.strip().lower())
    return benar is not None and hmac.compare_digest(sandi.encode(), str(benar).encode())


def isi_akun(user, sandi):
    st.session_state["lg_user"] = user
    st.session_state["lg_pass"] = sandi


def form_login():
    st.markdown("""
    <style>
    .login-kepala {text-align:center; margin: 14px 0 6px;}
    .login-lencana {display:inline-block; background:#d1fae5; color:#065f46; font-size:.8rem; font-weight:600;
                 padding:5px 14px; border-radius:99px; margin-bottom:10px;}
    .login-ikon {width:72px; height:72px; border-radius:50%; margin:0 auto 12px;
                 display:flex; align-items:center; justify-content:center; font-size:2.2rem;
                 background:linear-gradient(135deg,#065f46,#16a34a);
                 box-shadow:0 8px 20px rgba(6,95,70,.3);}
    .login-kepala h2 {margin:0; padding:0; color:#065f46; font-size:1.6rem;}
    .login-kepala p {margin:6px 0 0; color:#6b7280 !important;}
    [data-testid="stForm"] {background:#fff; border:1px solid #d1fae5; border-radius:18px;
                 padding:26px 26px 18px; box-shadow:0 10px 30px rgba(6,95,70,.12);}
    [data-testid="stForm"] input {border-radius:10px;}
    [data-testid="stFormSubmitButton"], [data-testid="stFormSubmitButton"] > div {width:100% !important;}
    [data-testid="stFormSubmitButton"] button {width:100% !important; min-height:44px; background:linear-gradient(135deg,#065f46,#16a34a);
                 color:#fff; border:0; border-radius:10px; padding:.55rem 0; font-weight:600;}
    [data-testid="stFormSubmitButton"] button p {color:#fff !important;}
    .demo-judul {font-size:.75rem; font-weight:700; letter-spacing:.06em; color:#6b7280; margin:18px 0 8px;}
    .demo-kartu {font-size:.9rem; line-height:1.55;}
    .demo-kartu code {font-size:.78rem; white-space:nowrap;}
    .login-catatan {text-align:center; font-size:.85rem; color:#6b7280; margin-top:10px;}
    </style>
    <div class="login-kepala">
      <div class="login-lencana">🌿 Sistem Deteksi Penyakit Daun Singkong</div>
      <h2>Masuk ke Dashboard</h2>
      <p>Login untuk melihat grafik dan riwayat deteksi</p>
    </div>
    """, unsafe_allow_html=True)
    _, tengah, _ = st.columns([1, 3, 1])
    with tengah:
        with st.form("login"):
            user = st.text_input("Username", placeholder="Masukkan username", key="lg_user")
            sandi = st.text_input("Password", type="password", placeholder="Masukkan password", key="lg_pass")
            kirim = st.form_submit_button("Masuk", width="stretch")
        if kirim:
            if cek_login(user, sandi):
                st.session_state["admin"] = user.strip().lower()
                st.rerun()
            st.error("Username atau password salah.")
        try:
            akun = dict(st.secrets["akun"])
        except Exception:
            akun = {}
        if akun:
            st.markdown('<div class="demo-judul">AKUN UJI COBA / DEMO</div>', unsafe_allow_html=True)
            warna = ["🔵", "🟢", "🟠"]
            nama = {"admin": "Admin", "dosen": "Dosen / Penguji"}
            kolom = st.columns(len(akun))
            for i, (u, p) in enumerate(akun.items()):
                with kolom[i]:
                    with st.container(border=True):
                        st.markdown(
                            f'<div class="demo-kartu">{warna[i % 3]} <b>{nama.get(u, u.title())}</b><br>'
                            f'User: <code>{u}</code><br>Pass: <code>{p}</code></div>',
                            unsafe_allow_html=True)
                        st.button("1-Klik Isi", key=f"isi_{u}", width="stretch",
                                  on_click=isi_akun, args=(u, str(p)))
        st.markdown('<div class="login-catatan">Halaman Deteksi bisa dipakai tanpa login.</div>',
                    unsafe_allow_html=True)


def halaman_deteksi():
    file = st.file_uploader("Unggah foto daun singkong", type=["jpg", "jpeg", "png"])
    if not file:
        st.info("Tips: foto satu daun dari dekat, cukup terang, dan tidak buram.")
        return
    gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    kiri, kanan = st.columns([1, 1.25], gap="medium")
    kiri.image(gambar, width="stretch")

    with st.spinner("Menganalisis..."):
        kelas, yakin, semua = predict(np.array(gambar))
    info = INFO[kelas]

    dicatat = st.session_state.setdefault("dicatat", set())
    if file.file_id not in dicatat:
        catat(file.name, kelas, yakin)
        dicatat.add(file.file_id)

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


def halaman_dashboard():
    df = riwayat()
    a, b, c = st.columns(3)
    a.metric("Total deteksi", len(df))
    b.metric("Terdeteksi sakit", int((df["Kelas"] != "Cassava___healthy").sum()) if len(df) else 0)
    c.metric("Rata-rata probabilitas", f"{df['Probabilitas'].mean():.1%}" if len(df) else "-")
    if df.empty:
        st.info("Belum ada deteksi. Data muncul setelah ada yang mengunggah foto di halaman Deteksi.")
        return

    st.subheader("Jumlah deteksi per kondisi")
    hitung = df["Hasil"].str.split(" \\(").str[0].value_counts()

    st.bar_chart(hitung, color="#16a34a", horizontal=True)

    st.subheader("Deteksi per hari")
    per_hari = pd.to_datetime(df["Waktu"]).dt.date.value_counts().sort_index()
    st.line_chart(per_hari, color="#065f46")

    low = int((df["Probabilitas"] < 0.6).sum())
    st.caption(f"{low} deteksi memiliki probabilitas di bawah 60% (model kurang yakin).")


def halaman_riwayat():
    df = riwayat()
    if df.empty:
        st.info("Belum ada riwayat deteksi.")
        return
    pilihan = st.multiselect("Filter kondisi", sorted(df["Hasil"].unique()))
    cari = st.text_input("Cari nama file")
    tampil = df.copy()
    if pilihan:
        tampil = tampil[tampil["Hasil"].isin(pilihan)]
    if cari:
        tampil = tampil[tampil["File"].str.contains(cari, case=False, na=False)]
    tampil = tampil.sort_values("Waktu", ascending=False)
    st.dataframe(tampil[["Waktu", "File", "Hasil", "Probabilitas"]], hide_index=True,
                 width="stretch",
                 column_config={"Probabilitas": st.column_config.ProgressColumn(
                     "Probabilitas", min_value=0.0, max_value=1.0, format="percent")})
    st.download_button("⬇️ Unduh CSV", tampil.drop(columns="Kelas").to_csv(index=False).encode("utf-8"),
                       "riwayat_deteksi.csv", "text/csv")
    st.caption("Riwayat tersimpan selama aplikasi aktif. Jika aplikasi restart atau tidur lama, riwayat kosong lagi.")


def halaman_tentang():
    st.write("EfficientNetB0 (transfer learning), input 300×300 piksel, 5 kelas.")
    a, b, c = st.columns(3)
    a.metric("Akurasi data uji", "85,2%")
    b.metric("Macro F1", "0,750")
    c.metric("Gambar uji", "3.196")
    st.markdown("\n".join(f"- {v['nama']}" for v in INFO.values()))
    st.caption("Model hanya mengenal kelas di atas, sehingga foto selain daun singkong "
               "tetap akan diberi salah satu label.")


with st.sidebar:
    st.markdown("### 🌿 Menu")
    admin = st.session_state.get("admin")
    menu = st.radio("Halaman", ["🔍 Deteksi", "📊 Dashboard", "🗂️ Riwayat", "ℹ️ Tentang Model"],
                    label_visibility="collapsed")
    st.divider()
    if admin:
        st.caption(f"Masuk sebagai **{admin}**")
        if st.button("Keluar"):
            st.session_state.pop("admin", None)
            st.rerun()
    else:
        st.caption("Dashboard dan Riwayat khusus admin.")

if menu == "🔍 Deteksi":
    halaman_deteksi()
elif menu == "ℹ️ Tentang Model":
    halaman_tentang()
elif not admin:
    form_login()
elif menu == "📊 Dashboard":
    halaman_dashboard()
else:
    halaman_riwayat()
