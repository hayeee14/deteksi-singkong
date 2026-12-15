import hmac
import io
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from fpdf import FPDF

from predict import predict, load_resources  # berasal dari folder paket_web_app (Cell 13)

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
.kpi-baris {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 4px 0 14px;}
.kpi {background: #fff; border-radius: 14px; padding: 12px 14px; box-shadow: 0 4px 16px rgba(0,0,0,.08);}
.kpi small {color: #6b7280;}
.kpi div {font-size: 1.15rem; font-weight: 600; color: #065f46; margin-top: 2px;}
@media (max-width: 640px) {.kpi-baris {grid-template-columns: repeat(2, 1fr);}}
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
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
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
      <h2>Masuk ke Aplikasi</h2>
      <p>Silakan login untuk menggunakan aplikasi</p>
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
            warna = ["#2563eb", "#16a34a", "#ea580c"]
            nama = {"admin": "Admin", "dosen": "Dosen / Penguji"}
            kolom = st.columns(len(akun))
            for i, (u, p) in enumerate(akun.items()):
                with kolom[i]:
                    with st.container(border=True):
                        st.markdown(
                            f'<div class="demo-kartu"><span style="color:{warna[i % 3]}">●</span> <b>{nama.get(u, u.title())}</b><br>'
                            f'User: <code>{u}</code><br>Pass: <code>{p}</code></div>',
                            unsafe_allow_html=True)
                        st.button("1-Klik Isi", key=f"isi_{u}", width="stretch",
                                  on_click=isi_akun, args=(u, str(p)))


M_DETEKSI, M_DASH = ":material/search: Deteksi", ":material/bar_chart: Dashboard"
M_RIWAYAT, M_TENTANG = ":material/history: Riwayat", ":material/info: Tentang Model"
MAKS_FOTO = 30
FORMAT = ["jpg", "jpeg", "png"]


def buka(data, maks=None):
    gambar = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if maks:
        gambar.thumbnail((maks, maks))
    return gambar


@st.cache_data(show_spinner=False, max_entries=64)
def analisis(data):
    return predict(np.array(buka(data)))


def _jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


@st.cache_data(show_spinner=False, max_entries=16)
def peta_panas(data, kelas):
    """Grad-CAM pada keluaran terakhir EfficientNetB0 untuk kelas hasil. Mengembalikan PNG (bytes)."""
    import tensorflow as tf
    model, nama_kelas, cfg = load_resources()
    ukuran = cfg["img_size"]
    idx = nama_kelas.index(kelas)
    gambar = buka(data, 640)
    x = tf.cast(tf.image.resize(np.array(buka(data)), [ukuran, ukuran]), tf.float32)[None]
    backbone = model.get_layer("efficientnetb0")
    with tf.GradientTape() as tape:
        fmap = backbone(x, training=False)
        tape.watch(fmap)
        y = fmap
        for lap in model.layers[2:]:
            y = lap(y, training=False)
        skor = y[:, idx]
    grad = tape.gradient(skor, fmap)
    bobot = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(fmap * bobot, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize(gambar.size, Image.BICUBIC)) / 255.0
    dasar = np.asarray(gambar) / 255.0
    alfa = (0.15 + 0.5 * cam)[..., None]
    hasil = (1 - alfa) * dasar + alfa * _jet(cam)
    buf = io.BytesIO()
    Image.fromarray((hasil * 255).astype("uint8")).save(buf, "PNG")
    return buf.getvalue()


def catat_sekali(file, kelas, yakin):
    dicatat = st.session_state.setdefault("dicatat", set())
    if file.file_id not in dicatat:
        catat(file.name, kelas, yakin)
        dicatat.add(file.file_id)


def batang_probabilitas(semua):
    baris = "".join(
        f'<div class="bar"><div class="label"><span>{INFO[k]["nama"]}</span><span>{p:.1%}</span></div>'
        f'<div class="jalur"><div class="isi" style="width:{p*100:.1f}%;background:{INFO[k]["warna"]}">'
        f'</div></div></div>'
        for k, p in sorted(semua.items(), key=lambda x: -x[1]))
    st.markdown(baris, unsafe_allow_html=True)


def _t(teks):
    return str(teks).encode("latin-1", "replace").decode("latin-1")


def _jpeg(gambar):
    buf = io.BytesIO()
    gambar.convert("RGB").save(buf, "JPEG", quality=88)
    buf.seek(0)
    return buf


def pdf_tunggal(nama_file, gambar, cam_png, kelas, yakin, semua):
    info = INFO[kelas]
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(True, 15)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "Laporan Deteksi Penyakit Daun Singkong", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100)
    pdf.cell(0, 6, _t(f"File: {nama_file}  |  {datetime.now(WIB):%d-%m-%Y %H:%M} WIB"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(3)
    y0 = pdf.get_y()
    lebar = 88
    tinggi = lebar * gambar.height / gambar.width
    pdf.image(_jpeg(gambar), x=10, y=y0, w=lebar)
    if cam_png:
        pdf.image(io.BytesIO(cam_png), x=112, y=y0, w=lebar)
    pdf.set_y(y0 + tinggi + 1)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100)
    pdf.cell(lebar + 4, 5, "Foto asli")
    pdf.cell(0, 5, "Grad-CAM (area yang paling berpengaruh pada hasil)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _t(f"Hasil: {info['nama']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, f"Probabilitas: {yakin:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Probabilitas semua kelas", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for k, p in sorted(semua.items(), key=lambda x: -x[1]):
        pdf.cell(0, 5.5, _t(f"- {INFO[k]['nama']}: {p:.1%}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Penjelasan", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, _t(info["ciri"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Saran penanganan", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for sar in info["saran"]:
        pdf.multi_cell(0, 5.5, _t(f"- {sar}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100)
    pdf.multi_cell(0, 4.5, "Hasil ini perkiraan model (EfficientNetB0). Untuk keputusan di lahan, "
                   "konsultasikan dengan penyuluh pertanian.", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def pdf_banyak(df):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(True, 15)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "Laporan Deteksi Banyak Foto", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100)
    pdf.cell(0, 6, _t(f"{len(df)} foto  |  {datetime.now(WIB):%d-%m-%Y %H:%M} WIB"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(10, 7, "No", border=1)
    pdf.cell(70, 7, "File", border=1)
    pdf.cell(75, 7, "Hasil", border=1)
    pdf.cell(0, 7, "Prob.", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for i, r in enumerate(df.itertuples(), 1):
        pdf.cell(10, 6.5, str(i), border=1)
        pdf.cell(70, 6.5, _t(str(r.File)[:38]), border=1)
        pdf.cell(75, 6.5, _t(r.Hasil), border=1)
        pdf.cell(0, 6.5, f"{r.Probabilitas:.1%}", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Ringkasan", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for nama, n in df["Hasil"].value_counts().items():
        pdf.cell(0, 5.5, _t(f"- {nama}: {n} foto"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _skala():
    return alt.Scale(domain=[v["nama"] for v in INFO.values()], range=[v["warna"] for v in INFO.values()])


def grafik_donat(df):
    hit = df["Hasil"].value_counts().rename_axis("Kondisi").reset_index(name="Jumlah")
    return alt.Chart(hit).mark_arc(innerRadius=60, outerRadius=105, stroke="#fff", strokeWidth=2).encode(
        theta="Jumlah:Q",
        color=alt.Color("Kondisi:N", scale=_skala(), legend=None),
        tooltip=["Kondisi", "Jumlah"]).properties(width=230, height=230)


def legenda_donat(df):
    hit = df["Hasil"].value_counts()
    warna = {v["nama"]: v["warna"] for v in INFO.values()}
    st.markdown("".join(
        f'<div style="font-size:.85rem;margin:2px 0"><span style="display:inline-block;width:10px;height:10px;'
        f'border-radius:50%;background:{warna.get(k, "#999")};margin-right:8px"></span>{k} — <b>{n}</b> '
        f'({n / len(df):.0%})</div>' for k, n in hit.items()), unsafe_allow_html=True)


def grafik_batang_kelas(df):
    hit = df["Hasil"].value_counts().rename_axis("Kondisi").reset_index(name="Jumlah")
    teks = alt.Chart(hit).mark_text(align="left", dx=4, color="#374151").encode(
        y=alt.Y("Kondisi:N", sort="-x"), x="Jumlah:Q", text="Jumlah:Q")
    bar = alt.Chart(hit).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("Kondisi:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("Jumlah:Q", title="Jumlah foto", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Kondisi:N", scale=_skala(), legend=None), tooltip=["Kondisi", "Jumlah"])
    return (bar + teks).properties(height=max(120, 48 * len(hit)))


def grafik_prob_foto(df):
    d = df.copy()
    d["Persen"] = d["Probabilitas"] * 100
    bar = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("File:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
        x=alt.X("Persen:Q", title="Probabilitas (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Hasil:N", scale=_skala(), legend=None),
        tooltip=["File", "Hasil", alt.Tooltip("Persen:Q", format=".1f", title="Probabilitas (%)")])
    garis = alt.Chart(pd.DataFrame({"x": [60]})).mark_rule(color="#dc2626", strokeDash=[5, 4]).encode(x="x:Q")
    return (bar + garis).properties(height=max(160, 28 * len(d)))


def grafik_sebaran(df):
    d = df.copy()
    d["Persen"] = d["Probabilitas"] * 100
    return alt.Chart(d).mark_bar(color="#16a34a", cornerRadiusEnd=4).encode(
        x=alt.X("Persen:Q", bin=alt.Bin(step=10, extent=[0, 100]), title="Probabilitas (%)"),
        y=alt.Y("count():Q", title="Jumlah foto", axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("count():Q", title="Jumlah foto")]).properties(height=220)


def tab_satu():
    file = st.file_uploader("Unggah foto daun singkong", type=FORMAT, key="satu")
    if not file:
        st.info("Tips: foto satu daun dari dekat, cukup terang, dan tidak buram.")
        return
    data = file.getvalue()
    gambar = buka(data, 640)
    with st.spinner("Menganalisis..."):
        kelas, yakin, semua = analisis(data)
    catat_sekali(file, kelas, yakin)
    info = INFO[kelas]

    cam_png = None
    try:
        with st.spinner("Membuat Grad-CAM..."):
            cam_png = peta_panas(data, kelas)
    except Exception:
        pass

    kiri, kanan = st.columns(2, gap="medium")
    kiri.image(gambar, caption="Foto asli", width="stretch")
    if cam_png:
        kanan.image(cam_png, caption="Grad-CAM: area yang paling berpengaruh", width="stretch")
    else:
        kanan.info("Grad-CAM tidak tersedia untuk foto ini.")

    st.markdown(
        f'<div class="hasil" style="--w:{info["warna"]}">'
        f'<div>Hasil deteksi</div><div class="judul">{info["nama"]}</div>'
        f'<div>Probabilitas: <b>{yakin:.1%}</b></div></div>',
        unsafe_allow_html=True)
    if yakin < 0.6:
        st.warning("Model kurang yakin. Coba foto yang lebih dekat dan terang.")
    if cam_png:
        st.caption("Warna merah/kuning pada Grad-CAM menunjukkan bagian daun yang paling mendukung "
                   "hasil. Jika sorotan jatuh di latar belakang, hasil perlu diperiksa ulang.")

    st.subheader("Penjelasan")
    st.write(info["ciri"])
    st.markdown("\n".join(f"- {s}" for s in info["saran"]))
    st.caption("Hasil ini perkiraan model. Untuk keputusan di lahan, konsultasikan dengan penyuluh pertanian.")

    st.subheader("Probabilitas semua kelas")
    batang_probabilitas(semua)

    st.download_button("Unduh laporan PDF", pdf_tunggal(file.name, gambar, cam_png, kelas, yakin, semua),
                       f"laporan_{file.name.rsplit('.', 1)[0]}.pdf", "application/pdf",
                       icon=":material/download:")


def tab_banyak():
    files = st.file_uploader("Unggah banyak foto daun singkong", type=FORMAT,
                             accept_multiple_files=True, key="banyak")
    if not files:
        st.info(f"Pilih beberapa foto sekaligus (maksimal {MAKS_FOTO}). Hasilnya jadi satu tabel.")
        return
    if len(files) > MAKS_FOTO:
        st.warning(f"Hanya {MAKS_FOTO} foto pertama yang diproses.")
        files = files[:MAKS_FOTO]

    baris, gagal = [], []
    bar = st.progress(0, text="Menganalisis...")
    for i, f in enumerate(files, 1):
        try:
            kelas, yakin, _ = analisis(f.getvalue())
        except Exception:
            gagal.append(f.name)
            continue
        catat_sekali(f, kelas, yakin)
        baris.append({"File": f.name, "Kelas": kelas, "Hasil": INFO[kelas]["nama"], "Probabilitas": yakin})
        bar.progress(i / len(files), text=f"Menganalisis {i}/{len(files)}")
    bar.empty()
    if gagal:
        st.warning("Foto tidak bisa dibaca: " + ", ".join(gagal))
    if not baris:
        return

    df = pd.DataFrame(baris)
    sehat = int((df["Kelas"] == "Cassava___healthy").sum())
    kartu = [("Foto diproses", str(len(df))), ("Terdeteksi sakit", str(len(df) - sehat)),
             ("Daun sehat", str(sehat)), ("Rata-rata probabilitas", f"{df['Probabilitas'].mean():.1%}")]
    st.markdown('<div class="kpi-baris">' + "".join(
        f'<div class="kpi"><small>{j}</small><div>{n}</div></div>' for j, n in kartu) + '</div>',
        unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.subheader("Komposisi kondisi")
        st.altair_chart(grafik_donat(df), width="content")
        legenda_donat(df)
    with g2:
        st.subheader("Jumlah per kondisi")
        st.altair_chart(grafik_batang_kelas(df), width="stretch")

    st.subheader("Probabilitas tiap foto")
    st.altair_chart(grafik_prob_foto(df), width="stretch")
    st.caption("Garis merah putus-putus = batas 60%. Foto di sebelah kiri garis berarti model kurang yakin.")

    with st.expander("Lihat tabel hasil"):
        st.dataframe(df[["File", "Hasil", "Probabilitas"]], hide_index=True, width="stretch",
                     column_config={"Probabilitas": st.column_config.ProgressColumn(
                         "Probabilitas", min_value=0.0, max_value=1.0, format="percent")})
    k1, k2 = st.columns(2)
    k1.download_button("Unduh CSV", df[["File", "Hasil", "Probabilitas"]].to_csv(index=False).encode("utf-8"),
                       "hasil_deteksi.csv", "text/csv", width="stretch", icon=":material/download:")
    k2.download_button("Unduh laporan PDF", pdf_banyak(df), "laporan_banyak_foto.pdf",
                       "application/pdf", width="stretch", icon=":material/download:")


def halaman_deteksi():
    satu, banyak = st.tabs([":material/image: Satu foto", ":material/photo_library: Banyak foto"])
    with satu:
        tab_satu()
    with banyak:
        tab_banyak()


def halaman_dashboard():
    df = riwayat()
    sakit = df[df["Kelas"] != "Cassava___healthy"] if len(df) else df
    terbanyak = sakit["Hasil"].str.split(" \\(").str[0].value_counts() if len(sakit) else None
    kartu = [
        ("Total deteksi", str(len(df))),
        ("Terdeteksi sakit", str(len(sakit))),
        ("Penyakit terbanyak", f"{terbanyak.index[0]} ({terbanyak.iloc[0]})" if terbanyak is not None else "-"),
        ("Deteksi terakhir", df["Waktu"].iloc[-1][11:16] + " WIB" if len(df) else "-"),
    ]
    st.markdown(
        '<div class="kpi-baris">' + "".join(
            f'<div class="kpi"><small>{j}</small><div>{n}</div></div>' for j, n in kartu) + '</div>',
        unsafe_allow_html=True)
    if df.empty:
        st.info("Belum ada deteksi. Data muncul setelah ada yang mengunggah foto di halaman Deteksi.")
        return

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.subheader("Komposisi kondisi")
        st.altair_chart(grafik_donat(df), width="content")
        legenda_donat(df)
    with g2:
        st.subheader("Jumlah per kondisi")
        st.altair_chart(grafik_batang_kelas(df), width="stretch")

    st.subheader("Sebaran probabilitas")
    st.altair_chart(grafik_sebaran(df), width="stretch")

    st.subheader("Deteksi per hari")
    per_hari = pd.to_datetime(df["Waktu"]).dt.date.value_counts().sort_index()
    st.bar_chart(per_hari, color="#065f46")

    low = int((df["Probabilitas"] < 0.6).sum())
    st.caption(f"Rata-rata probabilitas {df['Probabilitas'].mean():.1%}. "
               f"{low} deteksi memiliki probabilitas di bawah 60% (model kurang yakin).")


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
    st.download_button("Unduh CSV", tampil.drop(columns="Kelas").to_csv(index=False).encode("utf-8"),
                       "riwayat_deteksi.csv", "text/csv", icon=":material/download:")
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


if not st.session_state.get("admin"):
    form_login()
    st.stop()

with st.sidebar:
    st.markdown("### 🌿 Menu")
    menu = st.radio("Halaman", [M_DETEKSI, M_DASH, M_RIWAYAT, M_TENTANG],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Masuk sebagai **{st.session_state['admin']}**")
    if st.button("Keluar"):
        st.session_state.pop("admin", None)
        st.session_state.pop("lg_pass", None)
        st.rerun()

if menu == M_DETEKSI:
    halaman_deteksi()
elif menu == M_DASH:
    halaman_dashboard()
elif menu == M_RIWAYAT:
    halaman_riwayat()
else:
    halaman_tentang()
