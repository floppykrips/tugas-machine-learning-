"""Aplikasi Streamlit: Prediksi Risiko Diabetes. Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Folder tempat app.py berada (supaya path file benar di Streamlit Cloud)
BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="GlucoCheck - Deteksi Diabetes", page_icon="🩸", layout="wide")

FITUR = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# ---------- CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 0 !important; max-width: 1100px;}

.hero {background: linear-gradient(135deg, #0ea5a4 0%, #2563eb 100%);
  color: white; padding: 56px 40px; border-radius: 0 0 32px 32px; margin: 0 -1rem 28px -1rem;
  text-align: center; box-shadow: 0 12px 30px rgba(37,99,235,.25);}
.hero h1 {font-size: 2.8rem; font-weight: 700; margin: 0 0 8px 0; color: white;}
.hero p {font-size: 1.1rem; opacity: .92; margin: 0;}
.badge {display:inline-block; background: rgba(255,255,255,.2); padding: 6px 16px;
  border-radius: 999px; font-size: .85rem; margin-bottom: 14px;}

.card {background: white; border-radius: 20px; padding: 24px; height: 100%;
  box-shadow: 0 6px 20px rgba(15,42,67,.08); border: 1px solid #e6eef5;
  transition: transform .2s, box-shadow .2s;}
.card:hover {transform: translateY(-4px); box-shadow: 0 12px 28px rgba(15,42,67,.14);}
.card .icon {font-size: 2rem;} .card h4 {margin: 8px 0 4px 0; color: #0f2a43;}
.card p {color: #5b7186; font-size: .9rem; margin: 0;}

.section-title {font-size: 1.6rem; font-weight: 700; color: #0f2a43; margin: 36px 0 4px 0;}
.section-sub {color: #5b7186; margin-bottom: 18px;}

.result {border-radius: 20px; padding: 28px; text-align: center; color: white; margin-top: 12px;
  animation: pop .4s ease;}
.result.high {background: linear-gradient(135deg, #ef4444, #f97316);}
.result.low {background: linear-gradient(135deg, #10b981, #0ea5a4);}
.result h2 {margin: 0; font-size: 2rem; color: white;} .result .prob {font-size: 3rem; font-weight: 700;}
@keyframes pop {from {transform: scale(.94); opacity: 0;} to {transform: scale(1); opacity: 1;}}

div.stButton > button {background: linear-gradient(135deg, #0ea5a4, #2563eb); color: white;
  border: 0; border-radius: 999px; padding: 12px 36px; font-weight: 600; font-size: 1rem;
  width: 100%; box-shadow: 0 8px 18px rgba(37,99,235,.3); transition: transform .15s;}
div.stButton > button:hover {transform: scale(1.02); color: white;}
.disclaimer {background: #fff7e6; border-left: 5px solid #f59e0b; padding: 14px 18px;
  border-radius: 10px; color: #7a4d00; font-size: .9rem; margin-top: 24px;}
.footer {text-align: center; color: #8aa0b4; padding: 36px 0 12px 0; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

def add_features(d):
    """Fitur turunan (harus sama persis di training dan di aplikasi)."""
    d = d.copy()
    d["bmi_kelas"] = pd.cut(d["BMI"], bins=[0, 18.5, 25, 30, 200], labels=[0, 1, 2, 3]).astype(float)
    d["glukosa_tinggi"] = (d["Glucose"] >= 140).astype(float).where(d["Glucose"].notna())
    return d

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
st.markdown("""
<div class="hero">
  <div class="badge">🩸 Machine Learning • Skrining Dini</div>
  <h1>Cek Diabetes lu Biar Kaki Ga Ilang</h1>
  <p>Perkirakan risiko diabetes Anda dari 8 indikator kesehatan, hasil dalam hitungan detik.</p>
</div>
""", unsafe_allow_html=True)

m = info["metrik"][info["terbaik"]]
c1, c2, c3, c4 = st.columns(4)
kartu = [("🧠", "Model", info["terbaik"]), ("🎯", "Recall", f"{m['recall']:.0%}"),
         ("📈", "ROC-AUC", f"{m['roc_auc']:.2f}"), ("🗂️", "Data latih", f"{info['n_data']} pasien")]
for col, (ic, jd, ket) in zip((c1, c2, c3, c4), kartu):
    col.markdown(f'<div class="card"><div class="icon">{ic}</div><h4>{jd}</h4><p>{ket}</p></div>',
                 unsafe_allow_html=True)

# ---------- FORM ----------
st.markdown('<div class="section-title">Cek Risiko Anda</div>'
            '<div class="section-sub">Isi data berikut sesuai hasil pemeriksaan terakhir.</div>',
            unsafe_allow_html=True)

with st.container(border=True):
    a, b = st.columns(2)
    umur = a.slider("Umur (tahun)", 18, 90, 35)
    hamil = b.number_input("Jumlah kehamilan", 0, 20, 0)
    glukosa = a.slider("Glukosa plasma (mg/dL)", 40, 250, 110)
    tekanan = b.slider("Tekanan darah diastolik (mm Hg)", 30, 130, 72)
    tinggi_bb = a.slider("BMI (kg/m²)", 12.0, 70.0, 26.0, 0.1)
    insulin = b.slider("Insulin serum 2 jam (µU/mL)", 0, 850, 80)
    kulit = a.slider("Ketebalan lipatan kulit (mm)", 0, 100, 20)
    dpf = b.slider("Diabetes Pedigree Function (riwayat keluarga)", 0.05, 2.5, 0.4, 0.01)
    klik = st.button("🔍 Prediksi Sekarang")

if klik:
    data = pd.DataFrame([[hamil, glukosa, tekanan, kulit, insulin, tinggi_bb, dpf, umur]], columns=FITUR)
    data = data.replace({"Glucose": {0: None}, "BloodPressure": {0: None}, "SkinThickness": {0: None},
                         "Insulin": {0: None}, "BMI": {0: None}}).astype(float)
    prob = model.predict_proba(add_features(data))[0, 1]
    tinggi = prob >= 0.5
    st.markdown(f"""
    <div class="result {'high' if tinggi else 'low'}">
      <h2>{'⚠️ Risiko Tinggi' if tinggi else '✅ Risiko Rendah'}</h2>
      <div class="prob">{prob:.0%}</div>
      <div>probabilitas diabetes menurut model</div>
    </div>""", unsafe_allow_html=True)
    st.progress(float(prob))
    if tinggi:
        st.info("Disarankan memeriksakan gula darah (HbA1c / GDP) ke fasilitas kesehatan.")

# ---------- INFO ----------
st.markdown('<div class="section-title">Tentang Model</div>', unsafe_allow_html=True)
tabel = pd.DataFrame(info["metrik"]).T[["akurasi", "precision", "recall", "f1", "roc_auc"]].astype(float).round(3)
st.dataframe(tabel, use_container_width=True)
st.caption(f"Model terbaik dipilih dari recall tertinggi lalu F1: **{info['terbaik']}**. "
           "Dataset: Pima Indians Diabetes (Kaggle/UCI).")

st.markdown('<div class="disclaimer"><b>Penting:</b> aplikasi ini hanya untuk edukasi dan bukan '
            'pengganti diagnosis dokter.</div>', unsafe_allow_html=True)
st.markdown('<div class="footer">Dibuat oleh Bagas Pratama • NPM 202343500161 • Machine Learning</div>',
            unsafe_allow_html=True)
