"""Cek Diabetes - Aplikasi Streamlit prediksi risiko diabetes. Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Folder tempat app.py berada (supaya path file benar di Streamlit Cloud)
BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Cek Diabetes", page_icon="🩸", layout="wide")

FITUR = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
NOL_ARTINYA_KOSONG = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# ---------- CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
#MainMenu, footer, header {visibility: hidden;}
.stApp {
  background:
    radial-gradient(900px 420px at 8% -8%, #cff3f0 0%, transparent 60%),
    radial-gradient(800px 420px at 100% 0%, #d8e6ff 0%, transparent 55%),
    #f5f8fc;
  color: #0f2a43;
}
.block-container {padding-top: 0 !important; max-width: 1100px;}

/* teks widget tetap terbaca walau browser pakai dark mode */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
.stTabs [data-baseweb="tab"] p, [data-testid="stExpander"] summary p {color: #0f2a43 !important;}
.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid #dbe6f0;}
.stTabs [data-baseweb="tab"] {border-radius: 12px 12px 0 0; padding: 10px 18px; font-weight: 600;}
.stTabs [aria-selected="true"] p {color: #0ea5a4 !important;}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,.85); border-radius: 22px; border: 1px solid #e3edf6;
  box-shadow: 0 8px 28px rgba(15,42,67,.07);}

/* bagian Cek Risiko: semua teks formulir (label, angka di samping slider, isian) berwarna hitam */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stSlider"] p, [data-testid="stSlider"] label,
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stNumberInput"] label p, [data-testid="stNumberInput"] button,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong {color: #000 !important;}
[data-testid="stNumberInput"] input {color: #000 !important; -webkit-text-fill-color: #000 !important;
  background: #fff !important;}
[data-testid="stTooltipIcon"] svg {color: #000 !important;}

/* hero */
.hero {background: linear-gradient(135deg, #0ea5a4 0%, #2563eb 100%); color: white;
  padding: 60px 40px 84px 40px; border-radius: 0 0 36px 36px; margin: 0 -1rem 0 -1rem;
  text-align: center; box-shadow: 0 14px 34px rgba(37,99,235,.28); position: relative; overflow: hidden;}
.hero:before {content: ""; position: absolute; width: 360px; height: 360px; right: -90px; top: -140px;
  background: rgba(255,255,255,.10); border-radius: 50%;}
.hero:after {content: ""; position: absolute; width: 240px; height: 240px; left: -70px; bottom: -120px;
  background: rgba(255,255,255,.08); border-radius: 50%;}
.hero h1 {font-size: 3rem; font-weight: 700; margin: 0 0 10px 0; color: white; position: relative;}
.hero p {font-size: 1.08rem; opacity: .93; margin: 0 auto; max-width: 640px; color: white; position: relative;}
.badge {display: inline-block; background: rgba(255,255,255,.2); padding: 6px 16px; color: white;
  border-radius: 999px; font-size: .85rem; margin-bottom: 16px; position: relative;}

/* stat tiles */
.stat {display: flex; align-items: center; gap: 14px; background: white; border-radius: 18px;
  padding: 16px 18px; margin-top: -44px; position: relative; z-index: 2; border: 1px solid #e6eef5;
  box-shadow: 0 10px 26px rgba(15,42,67,.10);}
.stat-ic {font-size: 1.7rem;}
.stat-val {font-weight: 700; color: #0f2a43; font-size: 1rem; line-height: 1.2;}
.stat-lbl {color: #6b8196; font-size: .8rem;}

/* judul section */
.section-title {font-size: 1.5rem; font-weight: 700; color: #0f2a43; margin: 28px 0 4px 0;}
.section-sub {color: #5b7186; margin-bottom: 16px;}

/* kartu umum */
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 8px 0 20px 0;}
.grid2 {display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin-bottom: 16px;}
.grid3 {display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px;}
@media (max-width: 800px) {.steps, .grid2, .grid3 {grid-template-columns: 1fr;} .hero h1 {font-size: 2.2rem;}}
.card {background: white; border-radius: 20px; padding: 22px; border: 1px solid #e6eef5;
  box-shadow: 0 6px 20px rgba(15,42,67,.06); transition: transform .2s, box-shadow .2s;}
.card:hover {transform: translateY(-3px); box-shadow: 0 12px 28px rgba(15,42,67,.12);}
.card h4 {margin: 8px 0 6px 0; color: #0f2a43; font-size: 1.05rem;}
.card p, .card li {color: #50667b; font-size: .92rem; margin: 0; line-height: 1.55;}
.card ul {margin: 0; padding-left: 18px;}
.card .icon {font-size: 1.9rem;}
.num {display: inline-flex; width: 34px; height: 34px; align-items: center; justify-content: center;
  border-radius: 50%; color: white; font-weight: 700; background: linear-gradient(135deg, #0ea5a4, #2563eb);}

/* hasil */
.result {border-radius: 22px; padding: 30px; text-align: center; color: white; margin-top: 18px;
  animation: pop .4s ease; box-shadow: 0 14px 30px rgba(15,42,67,.18);}
.result.high {background: linear-gradient(135deg, #ef4444, #f97316);}
.result.low {background: linear-gradient(135deg, #10b981, #0ea5a4);}
.result h2 {margin: 0; font-size: 1.9rem; color: white;}
.result .prob {font-size: 3.4rem; font-weight: 700; line-height: 1.1; color: white;}
.result .sub {opacity: .95; color: white;}
.meter {height: 12px; background: rgba(255,255,255,.3); border-radius: 999px; margin: 16px auto 0 auto; max-width: 420px; overflow: hidden;}
.meter-fill {height: 100%; background: white; border-radius: 999px;}
@keyframes pop {from {transform: scale(.95); opacity: 0;} to {transform: scale(1); opacity: 1;}}
.note {display: flex; gap: 12px; align-items: flex-start; background: white; border: 1px solid #e6eef5;
  border-radius: 14px; padding: 12px 16px; margin-bottom: 10px; color: #35506a; font-size: .93rem;}

/* tombol */
div.stButton > button {background: linear-gradient(135deg, #0ea5a4, #2563eb); color: white;
  border: 0; border-radius: 999px; padding: 12px 36px; font-weight: 600; font-size: 1rem;
  width: 100%; box-shadow: 0 8px 18px rgba(37,99,235,.3); transition: transform .15s;}
div.stButton > button:hover {transform: scale(1.02); color: white; border: 0;}
div.stButton > button:focus {color: white;}

/* tabel */
.tbl-wrap {overflow-x: auto; background: white; border-radius: 18px; border: 1px solid #e6eef5;
  box-shadow: 0 6px 20px rgba(15,42,67,.06); margin-bottom: 14px;}
.tbl {width: 100%; border-collapse: collapse; font-size: .9rem;}
.tbl th {background: #eef5fb; color: #0f2a43; text-align: left; padding: 12px 14px; font-weight: 600;}
.tbl td {padding: 11px 14px; color: #35506a; border-top: 1px solid #edf2f7; vertical-align: top;}
.tbl tr.best td {background: #ecfdf9; font-weight: 600; color: #0f2a43;}

.disclaimer {background: #fff7e6; border-left: 5px solid #f59e0b; padding: 14px 18px;
  border-radius: 10px; color: #7a4d00; font-size: .9rem; margin-top: 24px;}
.footer {text-align: center; color: #5b7186; padding: 32px 0 12px 0; font-size: .85rem; line-height: 1.7;}
</style>
""", unsafe_allow_html=True)


# ---------- FUNGSI BANTU ----------
def html(s):
    """Tulis HTML tanpa indentasi/baris kosong supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown(" ".join(baris.strip() for baris in s.strip().splitlines()), unsafe_allow_html=True)


def tabel_html(header, baris, tebal=None):
    th = "".join(f"<th>{h}</th>" for h in header)
    tr = ""
    for i, r in enumerate(baris):
        kelas = ' class="best"' if tebal == i else ""
        tr += f"<tr{kelas}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    html(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>')


NAMA_MODEL = {
    "logistic regression": "Regresi Logistik",
    "random forest": "Hutan Acak",
    "gradient boosting": "Peningkat Gradien",
    "decision tree": "Pohon Keputusan",
    "svm": "Mesin Vektor Pendukung (SVM)",
    "knn": "K-Tetangga Terdekat (KNN)",
    "naive bayes": "Naive Bayes",
}


def nama_model(n):
    """Terjemahkan nama model ke bahasa Indonesia (kalau tidak dikenal, pakai nama aslinya)."""
    return NAMA_MODEL.get(str(n).strip().lower(), n)


def add_features(d):
    """Fitur turunan (harus sama persis di training dan di aplikasi)."""
    d = d.copy()
    d["bmi_kelas"] = pd.cut(d["BMI"], bins=[0, 18.5, 25, 30, 200], labels=[0, 1, 2, 3]).astype(float)
    d["glukosa_tinggi"] = (d["Glucose"] >= 140).astype(float).where(d["Glucose"].notna())
    return d


def kategori_bmi(b):
    if b < 18.5:
        return "kurus"
    if b < 25:
        return "normal"
    if b < 30:
        return "berat badan berlebih"
    return "obesitas"


def catatan_input(v):
    """Ringkasan sederhana dari angka yang diisi pengguna (bukan diagnosis)."""
    out = []
    g = v["glukosa"]
    if g >= 200:
        out.append(("🔴", f"Glukosa {g} mg/dL berada di rentang diabetes (≥ 200)."))
    elif g >= 140:
        out.append(("🟠", f"Glukosa {g} mg/dL berada di rentang prediabetes (140–199)."))
    else:
        out.append(("🟢", f"Glukosa {g} mg/dL masih di rentang normal (< 140)."))
    b = v["bmi"]
    ikon = "🟢" if 18.5 <= b < 25 else ("🟡" if b < 18.5 else "🟠")
    out.append((ikon, f"IMT {b:.1f} termasuk kategori {kategori_bmi(b)}."))
    if v["tekanan"] >= 90:
        out.append(("🟠", f"Tekanan darah diastolik {v['tekanan']} mm Hg tergolong tinggi (≥ 90)."))
    else:
        out.append(("🟢", f"Tekanan darah diastolik {v['tekanan']} mm Hg tidak tergolong tinggi."))
    if v["umur"] >= 45:
        out.append(("🟡", "Risiko diabetes naik seiring usia, jadi pemeriksaan gula darah rutin dianjurkan."))
    if v["dpf"] >= 0.63:
        out.append(("🟠", "Skor riwayat keluarga relatif tinggi dibanding data latih model."))
    return out


@st.cache_resource
def muat_model():
    return joblib.load(BASE_DIR / "model_diabetes.pkl")


@st.cache_data
def muat_metrik():
    with open(BASE_DIR / "metrik.json") as f:
        return json.load(f)


try:
    model, info = muat_model(), muat_metrik()
except FileNotFoundError:
    st.error(f"model_diabetes.pkl / metrik.json tidak ditemukan di folder {BASE_DIR}. "
             "Pastikan kedua file itu ada di folder yang sama dengan app.py "
             "(atau jalankan dulu: python train_model.py)")
    st.stop()

# ---------- HERO ----------
html("""
<div class="hero">
  <div class="badge">🩸 Pembelajaran Mesin • Skrining Dini</div>
  <h1>Cek Diabetes</h1>
  <p>Perkirakan risiko diabetes kamu dari 8 indikator kesehatan. Gratis, cepat,
  dan hasilnya langsung keluar dalam hitungan detik.</p>
</div>
""")

m = info["metrik"][info["terbaik"]]
ubin = [("🧠", nama_model(info["terbaik"]), "Model terbaik"), ("🎯", f"{m['recall']:.0%}", "Sensitivitas"),
        ("📈", f"{m['roc_auc']:.2f}", "AUC-ROC"), ("🗂️", f"{info['n_data']} pasien", "Data latih")]
for kol, (ic, nilai, label) in zip(st.columns(4), ubin):
    with kol:
        html(f'<div class="stat"><div class="stat-ic">{ic}</div>'
             f'<div><div class="stat-val">{nilai}</div><div class="stat-lbl">{label}</div></div></div>')

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Cek Risiko", "📖 Tentang Diabetes", "🧾 Panduan Indikator", "🧠 Tentang Model"])

# =====================================================================
# TAB 1 - CEK RISIKO
# =====================================================================
with tab1:
    html("""
    <div class="section-title">Cek Risiko Kamu</div>
    <div class="section-sub">Cuma butuh tiga langkah. Arahkan kursor ke tanda (?) di tiap kolom untuk melihat penjelasannya.</div>
    <div class="steps">
      <div class="card"><span class="num">1</span><h4>Isi data</h4>
        <p>Masukkan hasil pemeriksaan terakhir kamu di formulir di bawah.</p></div>
      <div class="card"><span class="num">2</span><h4>Klik prediksi</h4>
        <p>Model pembelajaran mesin menghitung probabilitas risiko diabetes.</p></div>
      <div class="card"><span class="num">3</span><h4>Baca hasilnya</h4>
        <p>Lihat probabilitas dan catatan dari data kamu, lalu konsultasi ke tenaga kesehatan.</p></div>
    </div>
    """)

    with st.expander("🧮 Belum tahu IMT (Indeks Massa Tubuh) kamu? Hitung di sini"):
        x, y = st.columns(2)
        bb = x.number_input("Berat badan (kg)", 20.0, 250.0, 60.0, 0.5)
        tb = y.number_input("Tinggi badan (cm)", 100.0, 230.0, 165.0, 0.5)
        bmi_hitung = bb / (tb / 100) ** 2
        st.markdown(f"IMT kamu **{bmi_hitung:.1f}** (kategori: {kategori_bmi(bmi_hitung)}). "
                    "Geser slider IMT di formulir ke angka ini.")

    with st.container(border=True):
        a, b = st.columns(2)
        umur = a.slider("Umur (tahun)", 18, 90, 35,
                        help="Risiko diabetes cenderung naik seiring bertambahnya usia.")
        hamil = b.number_input("Jumlah kehamilan", 0, 20, 0,
                               help="Berapa kali pernah hamil. Isi 0 jika belum pernah.")
        glukosa = a.slider("Glukosa plasma (mg/dL)", 40, 250, 110,
                           help="Kadar gula darah 2 jam setelah tes toleransi glukosa oral. "
                                "Normal < 140, prediabetes 140–199, diabetes ≥ 200.")
        tekanan = b.slider("Tekanan darah diastolik (mm Hg)", 30, 130, 72,
                           help="Angka bawah pada hasil tensi. Umumnya < 80 dianggap normal, ≥ 90 tinggi.")
        tinggi_bb = a.slider("IMT / Indeks Massa Tubuh (kg/m²)", 12.0, 70.0, 26.0, 0.1,
                             help="Berat (kg) dibagi tinggi (m) kuadrat. 18,5–24,9 normal, ≥ 25 berlebih, ≥ 30 obesitas.")
        insulin = b.slider("Insulin serum 2 jam (µU/mL)", 0, 850, 80,
                           help="Kadar insulin 2 jam setelah tes glukosa. Geser ke 0 jika tidak tahu "
                                "(akan dianggap data kosong).")
        kulit = a.slider("Ketebalan lipatan kulit (mm)", 0, 100, 20,
                         help="Ketebalan lipatan kulit trisep (lengan atas), perkiraan lemak tubuh. "
                              "Geser ke 0 jika tidak tahu.")
        dpf = b.slider("Skor Riwayat Keluarga Diabetes", 0.05, 2.5, 0.4, 0.01,
                       help="Skor yang menggambarkan kuatnya riwayat diabetes di keluarga. "
                            "Makin tinggi, makin besar faktor keturunan.")
        klik = st.button("🔍 Prediksi Sekarang")

    if klik:
        data = pd.DataFrame([[hamil, glukosa, tekanan, kulit, insulin, tinggi_bb, dpf, umur]], columns=FITUR)
        data[NOL_ARTINYA_KOSONG] = data[NOL_ARTINYA_KOSONG].replace(0, np.nan)
        prob = float(model.predict_proba(add_features(data.astype(float)))[0, 1])
        st.session_state["hasil"] = {
            "prob": prob,
            "input": {"glukosa": glukosa, "bmi": tinggi_bb, "tekanan": tekanan, "umur": umur, "dpf": dpf},
        }

    if "hasil" in st.session_state:
        prob = st.session_state["hasil"]["prob"]
        tinggi = prob >= 0.5
        html(f"""
        <div class="result {'high' if tinggi else 'low'}">
          <h2>{'⚠️ Risiko Tinggi' if tinggi else '✅ Risiko Rendah'}</h2>
          <div class="prob">{prob:.0%}</div>
          <div class="sub">probabilitas diabetes menurut model</div>
          <div class="meter"><div class="meter-fill" style="width:{prob * 100:.0f}%"></div></div>
        </div>
        """)

        st.markdown('<div class="section-title" style="font-size:1.2rem">Catatan dari data kamu</div>',
                    unsafe_allow_html=True)
        for ikon, teks in catatan_input(st.session_state["hasil"]["input"]):
            html(f'<div class="note"><span>{ikon}</span><span>{teks}</span></div>')

        if tinggi:
            st.info("Disarankan memeriksakan gula darah (HbA1c / GDP) ke fasilitas kesehatan "
                    "untuk pemeriksaan yang akurat.")
        else:
            st.success("Pertahankan pola hidup sehat dan tetap lakukan cek gula darah secara berkala.")
        st.caption("Hasil ini perkiraan statistik dari model, bukan diagnosis.")

# =====================================================================
# TAB 2 - TENTANG DIABETES
# =====================================================================
with tab2:
    html("""
    <div class="section-title">Apa itu diabetes?</div>
    <div class="section-sub">Diabetes melitus adalah kondisi kronis ketika kadar gula (glukosa) dalam darah
    terlalu tinggi karena tubuh kekurangan insulin atau tidak dapat menggunakannya dengan baik.</div>
    <div class="grid3">
      <div class="card"><div class="icon">1️⃣</div><h4>Tipe 1</h4>
        <p>Sistem imun merusak sel penghasil insulin. Biasanya muncul sejak muda dan butuh insulin seumur hidup.</p></div>
      <div class="card"><div class="icon">2️⃣</div><h4>Tipe 2</h4>
        <p>Tubuh kurang peka terhadap insulin. Paling umum terjadi dan sangat dipengaruhi gaya hidup serta keturunan.</p></div>
      <div class="card"><div class="icon">🤰</div><h4>Gestasional</h4>
        <p>Muncul saat kehamilan, biasanya hilang setelah melahirkan, tetapi menaikkan risiko diabetes tipe 2 di kemudian hari.</p></div>
    </div>
    <div class="section-title">Gejala yang perlu diwaspadai</div>
    <div class="grid2">
      <div class="card"><div class="icon">🚨</div><h4>Gejala umum</h4>
        <ul><li>Sering haus dan sering buang air kecil</li><li>Cepat lapar meski sudah makan</li>
        <li>Berat badan turun tanpa sebab jelas</li><li>Mudah lelah</li></ul></div>
      <div class="card"><div class="icon">👁️</div><h4>Tanda lainnya</h4>
        <ul><li>Penglihatan kabur</li><li>Luka sulit sembuh</li>
        <li>Kesemutan di tangan atau kaki</li><li>Kulit gatal atau infeksi berulang</li></ul></div>
    </div>
    <div class="section-title">Faktor risiko dan pencegahan</div>
    <div class="grid2">
      <div class="card"><div class="icon">⚠️</div><h4>Faktor risiko</h4>
        <ul><li>Berat badan berlebih atau obesitas</li><li>Riwayat diabetes di keluarga</li>
        <li>Kurang aktivitas fisik</li><li>Tekanan darah tinggi</li><li>Usia bertambah</li></ul></div>
      <div class="card"><div class="icon">💪</div><h4>Cara mencegah</h4>
        <ul><li>Makan seimbang, kurangi gula dan makanan olahan</li>
        <li>Olahraga, targetnya sekitar 150 menit per minggu</li>
        <li>Jaga berat badan ideal</li><li>Tidak merokok</li><li>Cek gula darah secara rutin</li></ul></div>
    </div>
    """)
    st.warning("Kalau kamu mengalami beberapa gejala di atas, jangan menunggu. Segera periksakan diri "
               "ke dokter atau fasilitas kesehatan terdekat.")

# =====================================================================
# TAB 3 - PANDUAN INDIKATOR
# =====================================================================
with tab3:
    html("""
    <div class="section-title">Panduan 8 indikator</div>
    <div class="section-sub">Ini arti tiap kolom di formulir dan rentang nilai yang umum dipakai sebagai acuan.</div>
    """)
    tabel_html(
        ["Indikator", "Artinya", "Acuan umum"],
        [
            ["<b>Umur</b>", "Usia kamu dalam tahun.", "Risiko meningkat seiring usia."],
            ["<b>Jumlah kehamilan</b>", "Berapa kali pernah hamil.", "Isi 0 jika belum pernah."],
            ["<b>Glukosa plasma</b>", "Gula darah 2 jam setelah tes toleransi glukosa oral (TTGO).",
             "Normal &lt; 140 mg/dL<br>Prediabetes 140–199<br>Diabetes ≥ 200"],
            ["<b>Tekanan darah diastolik</b>", "Angka bawah pada hasil tensi (tekanan saat jantung rileks).",
             "Normal umumnya &lt; 80 mm Hg<br>Tinggi ≥ 90"],
            ["<b>Ketebalan lipatan kulit</b>", "Tebal lipatan kulit di trisep, dipakai untuk memperkirakan lemak tubuh. "
             "Diukur memakai kaliper oleh tenaga kesehatan.", "Isi 0 jika tidak tahu."],
            ["<b>Insulin serum 2 jam</b>", "Kadar hormon insulin 2 jam setelah tes glukosa.",
             "Kisaran umum sekitar 16–166 µU/mL. Isi 0 jika tidak tahu."],
            ["<b>Indeks Massa Tubuh (IMT)</b>", "Indeks massa tubuh = berat (kg) / tinggi (m)².",
             "&lt; 18,5 kurus<br>18,5–24,9 normal<br>25–29,9 berlebih<br>≥ 30 obesitas"],
            ["<b>Skor Riwayat Keluarga Diabetes</b>", "Skor yang menghitung seberapa kuat riwayat diabetes di keluarga.",
             "Rata-rata data latih sekitar 0,47. Makin tinggi, faktor keturunan makin kuat."],
        ],
    )
    st.info("Angka acuan di atas hanya gambaran umum. Interpretasi yang tepat tetap perlu dari dokter.")

# =====================================================================
# TAB 4 - TENTANG MODEL
# =====================================================================
with tab4:
    html("""
    <div class="section-title">Seberapa bagus modelnya?</div>
    <div class="section-sub">Tiga model dilatih dan dibandingkan, lalu yang terbaik dipakai di aplikasi ini.</div>
    """)
    nama_urut = list(info["metrik"].keys())
    baris = []
    for n in nama_urut:
        v = info["metrik"][n]
        label = ("🏆 " if n == info["terbaik"] else "") + nama_model(n)
        baris.append([label] + [f"{float(v[k]):.3f}" for k in ("akurasi", "precision", "recall", "f1", "roc_auc")])
    tabel_html(["Model", "Akurasi", "Presisi", "Sensitivitas (Recall)", "Skor F1", "AUC-ROC"], baris,
               tebal=nama_urut.index(info["terbaik"]))
    st.caption(f"Model terbaik dipilih dari sensitivitas (recall) tertinggi, lalu skor F1: **{nama_model(info['terbaik'])}**. "
               "Kumpulan data: Pima Indians Diabetes (Kaggle/UCI).")

    html("""
    <div class="section-title">Cara membaca metrik</div>
    <div class="grid2">
      <div class="card"><h4>🎯 Sensitivitas (Recall)</h4><p>Dari semua orang yang benar-benar diabetes, berapa persen yang berhasil
        terdeteksi. Dibuat prioritas karena kasus yang terlewat lebih berbahaya.</p></div>
      <div class="card"><h4>🔎 Presisi</h4><p>Dari semua orang yang diprediksi diabetes, berapa persen yang memang diabetes.</p></div>
      <div class="card"><h4>✅ Akurasi</h4><p>Persentase seluruh prediksi (positif dan negatif) yang benar.</p></div>
      <div class="card"><h4>⚖️ Skor F1</h4><p>Gabungan presisi dan sensitivitas dalam satu angka. Makin dekat ke 1, makin seimbang.</p></div>
      <div class="card"><h4>📈 AUC-ROC</h4><p>Kemampuan model membedakan yang diabetes dan tidak. 0,5 setara menebak, 1,0 sempurna.</p></div>
      <div class="card"><h4>🧬 Cara kerja</h4><p>Model belajar pola dari data pasien (glukosa, IMT, usia, dan lainnya),
        lalu menghitung probabilitas untuk data baru yang kamu isi.</p></div>
    </div>
    <div class="section-title">Keterbatasan</div>
    <div class="card"><ul>
      <li>Data latih berasal dari pasien perempuan keturunan Pima Indian (usia 21 tahun ke atas), jadi belum tentu mewakili semua kelompok.</li>
      <li>Jumlah datanya relatif kecil, sehingga hasil bisa meleset untuk kasus yang tidak biasa.</li>
      <li>Model hanya memakai 8 indikator. Diagnosis sebenarnya butuh pemeriksaan laboratorium dan dokter.</li>
    </ul></div>
    """)

html('<div class="disclaimer"><b>Penting:</b> aplikasi ini hanya untuk edukasi dan bukan '
     'pengganti diagnosis dokter.</div>')
html('<div class="footer">Dibuat oleh <b>Bagas Pratama Putra</b> • NPM 202343500161<br>'
     'Dosen Pengampu: Nurfidah Dwitiyanti, M.Si</div>')
