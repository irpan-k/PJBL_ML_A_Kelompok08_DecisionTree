"""
Prediksi Status Kelulusan Siswa (Decision Tree)
Kelompok 8 - Machine Learning, Universitas Maritim Raja Ali Haji

Aplikasi demonstrasi: memuat Pipeline Scikit-learn yang sudah dilatih
(hasil_tahap3/model_decision_tree.joblib) dan memakainya untuk prediksi.
Tidak ada pelatihan ulang, tidak ada penyimpanan data pengguna.

Jalankan:  streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Konfigurasi dasar
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hasil_tahap3" / "model_decision_tree.joblib"
HASIL_UJI_PATH = BASE_DIR / "hasil_tahap3" / "perbandingan_model_data_uji.csv"
HASIL_CV_PATH = BASE_DIR / "hasil_tahap3" / "perbandingan_model_nested_cv.csv"
SKLEARN_MODEL_VERSION = "1.7.2"  # versi saat model disimpan (Notebook Tahap 3)

NAVY = "#1F2A44"
GOLD = "#C9A227"
CREAM = "#FBF7EE"

st.set_page_config(
    page_title="Prediksi Status Kelulusan Siswa",
    page_icon="🎓",
    layout="wide",
)

# --------------------------------------------------------------------------
# Definisi fitur (mengikuti data_dictionary.md)
#   kind: "cat" = kategorikal, "ord" = ordinal (pilihan angka), "num" = numerik
#   options: dict {kode_asli_dataset: label_tampilan}
# --------------------------------------------------------------------------
YES_NO = {"yes": "Ya", "no": "Tidak"}
SKALA_5 = {1: "1 (sangat rendah)", 2: "2", 3: "3", 4: "4", 5: "5 (sangat tinggi)"}
SKALA_BAIK = {1: "1 (sangat buruk)", 2: "2", 3: "3", 4: "4", 5: "5 (sangat baik)"}
PENDIDIKAN = {
    0: "0 - Tidak ada",
    1: "1 - SD (sampai kelas 4)",
    2: "2 - Kelas 5 sampai 9",
    3: "3 - Menengah atas",
    4: "4 - Pendidikan tinggi",
}
PEKERJAAN = {
    "teacher": "Guru",
    "health": "Bidang kesehatan",
    "services": "Pelayanan sipil (mis. administrasi, polisi)",
    "at_home": "Di rumah (tidak bekerja)",
    "other": "Lainnya",
}

SECTIONS = [
    {
        "title": "A. Profil dan Keluarga",
        "features": [
            dict(key="school", label="Sekolah", kind="cat", default="GP", demo="GP",
                 options={"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"},
                 desc="Sekolah tempat siswa belajar."),
            dict(key="sex", label="Jenis kelamin", kind="cat", default="F", demo="M",
                 options={"F": "Perempuan (F)", "M": "Laki-laki (M)"},
                 desc="Jenis kelamin siswa."),
            dict(key="age", label="Usia (tahun)", kind="num", default=17, demo=16,
                 min=15, max=22, desc="Usia siswa, rentang data 15 sampai 22 tahun."),
            dict(key="address", label="Tempat tinggal", kind="cat", default="U", demo="U",
                 options={"U": "Perkotaan (U)", "R": "Pedesaan (R)"},
                 desc="Tipe wilayah tempat tinggal siswa."),
            dict(key="famsize", label="Ukuran keluarga", kind="cat", default="GT3", demo="LE3",
                 options={"LE3": "3 orang atau kurang (LE3)", "GT3": "Lebih dari 3 orang (GT3)"},
                 desc="Jumlah anggota keluarga."),
            dict(key="Pstatus", label="Status orang tua", kind="cat", default="T", demo="A",
                 options={"T": "Tinggal bersama (T)", "A": "Terpisah (A)"},
                 desc="Apakah orang tua tinggal bersama atau terpisah."),
            dict(key="Medu", label="Pendidikan ibu", kind="ord", default=2, demo=3,
                 options=PENDIDIKAN, desc="Jenjang pendidikan terakhir ibu."),
            dict(key="Fedu", label="Pendidikan ayah", kind="ord", default=2, demo=4,
                 options=PENDIDIKAN, desc="Jenjang pendidikan terakhir ayah."),
            dict(key="Mjob", label="Pekerjaan ibu", kind="cat", default="other", demo="services",
                 options=PEKERJAAN, desc="Bidang pekerjaan ibu."),
            dict(key="Fjob", label="Pekerjaan ayah", kind="cat", default="other", demo="other",
                 options=PEKERJAAN, desc="Bidang pekerjaan ayah."),
            dict(key="guardian", label="Wali siswa", kind="cat", default="mother", demo="mother",
                 options={"mother": "Ibu", "father": "Ayah", "other": "Lainnya"},
                 desc="Siapa wali utama siswa."),
        ],
    },
    {
        "title": "B. Akademik dan Dukungan Belajar",
        "features": [
            dict(key="reason", label="Alasan memilih sekolah", kind="cat", default="course", demo="home",
                 options={"home": "Dekat rumah", "reputation": "Reputasi sekolah",
                          "course": "Pilihan program", "other": "Lainnya"},
                 desc="Alasan utama siswa memilih sekolah ini."),
            dict(key="traveltime", label="Waktu tempuh ke sekolah", kind="ord", default=1, demo=1,
                 options={1: "1 - Kurang dari 15 menit", 2: "2 - 15 sampai 30 menit",
                          3: "3 - 30 menit sampai 1 jam", 4: "4 - Lebih dari 1 jam"},
                 desc="Lama perjalanan dari rumah ke sekolah."),
            dict(key="studytime", label="Waktu belajar per minggu", kind="ord", default=2, demo=2,
                 options={1: "1 - Kurang dari 2 jam", 2: "2 - 2 sampai 5 jam",
                          3: "3 - 5 sampai 10 jam", 4: "4 - Lebih dari 10 jam"},
                 desc="Total waktu belajar mandiri dalam seminggu."),
            dict(key="failures", label="Kegagalan kelas sebelumnya", kind="ord", default=0, demo=0,
                 options={0: "0 kali", 1: "1 kali", 2: "2 kali", 3: "3 kali"},
                 desc="Berapa kali siswa pernah gagal pada kelas sebelumnya."),
            dict(key="schoolsup", label="Bimbingan tambahan dari sekolah", kind="cat", default="no", demo="yes",
                 options=YES_NO, desc="Mendapat bimbingan belajar tambahan dari sekolah."),
            dict(key="famsup", label="Dukungan belajar dari keluarga", kind="cat", default="yes", demo="yes",
                 options=YES_NO, desc="Mendapat dukungan belajar dari keluarga."),
            dict(key="paid", label="Les berbayar (mata pelajaran ini)", kind="cat", default="no", demo="yes",
                 options=YES_NO, desc="Mengikuti les berbayar pada mata pelajaran terkait."),
            dict(key="activities", label="Kegiatan ekstrakurikuler", kind="cat", default="no", demo="yes",
                 options=YES_NO, desc="Mengikuti kegiatan ekstrakurikuler."),
            dict(key="nursery", label="Pernah prasekolah", kind="cat", default="yes", demo="yes",
                 options=YES_NO, desc="Pernah mengikuti pendidikan prasekolah."),
            dict(key="higher", label="Ingin kuliah", kind="cat", default="yes", demo="yes",
                 options=YES_NO, desc="Ingin melanjutkan ke pendidikan tinggi."),
        ],
    },
    {
        "title": "C. Kebiasaan dan Kondisi Siswa",
        "features": [
            dict(key="internet", label="Akses internet di rumah", kind="cat", default="yes", demo="yes",
                 options=YES_NO, desc="Memiliki akses internet di rumah."),
            dict(key="romantic", label="Hubungan romantis", kind="cat", default="no", demo="no",
                 options=YES_NO, desc="Sedang menjalin hubungan romantis."),
            dict(key="famrel", label="Hubungan dengan keluarga", kind="ord", default=4, demo=5,
                 options=SKALA_BAIK, desc="Kualitas hubungan keluarga, 1 sangat buruk sampai 5 sangat baik."),
            dict(key="freetime", label="Waktu luang setelah sekolah", kind="ord", default=3, demo=3,
                 options={1: "1 (sangat sedikit)", 2: "2", 3: "3", 4: "4", 5: "5 (sangat banyak)"},
                 desc="Banyaknya waktu luang setelah pulang sekolah."),
            dict(key="goout", label="Keluar bersama teman", kind="ord", default=3, demo=3,
                 options={1: "1 (sangat jarang)", 2: "2", 3: "3", 4: "4", 5: "5 (sangat sering)"},
                 desc="Seberapa sering siswa keluar bersama teman."),
            dict(key="Dalc", label="Alkohol pada hari sekolah", kind="ord", default=1, demo=1,
                 options=SKALA_5, desc="Konsumsi alkohol hari kerja, 1 sangat rendah sampai 5 sangat tinggi."),
            dict(key="Walc", label="Alkohol pada akhir pekan", kind="ord", default=1, demo=1,
                 options=SKALA_5, desc="Konsumsi alkohol akhir pekan, 1 sangat rendah sampai 5 sangat tinggi."),
            dict(key="health", label="Kondisi kesehatan", kind="ord", default=5, demo=5,
                 options=SKALA_BAIK, desc="Kondisi kesehatan saat ini, 1 sangat buruk sampai 5 sangat baik."),
            dict(key="absences", label="Jumlah ketidakhadiran", kind="num", default=0, demo=2,
                 min=0, max=32, desc="Jumlah hari tidak hadir di sekolah (rentang data 0 sampai 32)."),
        ],
    },
]

FEATURES = {f["key"]: f for s in SECTIONS for f in s["features"]}
EXPECTED_FEATURES = list(FEATURES)  # 30 fitur
assert len(EXPECTED_FEATURES) == 30

# --------------------------------------------------------------------------
# Gaya tampilan
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 2rem; max-width: 1150px; }}
    h1, h2, h3, h4 {{ color: {NAVY}; }}
    .hero {{
        background: linear-gradient(135deg, {NAVY} 0%, #2E3E66 100%);
        border-radius: 16px; padding: 28px 32px; margin-bottom: 18px;
        border-bottom: 5px solid {GOLD};
    }}
    .hero .badge {{
        display:inline-block; background:{GOLD}; color:{NAVY}; font-weight:700;
        font-size:0.78rem; letter-spacing:.04em; padding:4px 12px; border-radius:999px;
        margin-bottom:10px;
    }}
    .hero h1 {{ color:#fff; margin:0; font-size:2rem; line-height:1.2; padding:0; }}
    .hero p {{ color:#E6DFC8; margin:6px 0 0 0; font-size:1.02rem; }}
    .hero .inst {{ color:{GOLD}; font-size:0.9rem; margin-top:14px; font-weight:600; }}
    .notice {{
        background:#F3EAC9; border-left:5px solid {GOLD}; color:{NAVY};
        padding:12px 16px; border-radius:8px; margin-bottom:14px; font-size:0.95rem;
    }}
    .hasil {{
        border-radius:16px; padding:26px 30px; margin-top:8px; color:#fff;
    }}
    .hasil.lulus {{ background: linear-gradient(135deg,#1E6B52,#2A8F6E); border-bottom:5px solid {GOLD}; }}
    .hasil.tidak {{ background: linear-gradient(135deg,#8C2F39,#B4474F); border-bottom:5px solid {GOLD}; }}
    .hasil .lbl {{ font-size:0.85rem; letter-spacing:.08em; opacity:.85; }}
    .hasil .status {{ font-size:2.4rem; font-weight:800; margin:2px 0 6px 0; }}
    .hasil .ring {{ font-size:1rem; opacity:.95; }}
    .stButton > button[kind="primary"] {{ font-weight:700; padding:0.7rem 1rem; }}
    .stButton > button[kind="primary"]:hover {{ background:{GOLD}; border-color:{GOLD}; color:{NAVY}; }}
    .foot {{ text-align:center; color:#6B7080; font-size:0.85rem; margin-top:28px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model(path: str):
    """Memuat Pipeline tersimpan. Mengembalikan (model, pesan_error)."""
    p = Path(path)
    if not p.exists():
        return None, (
            f"Berkas model tidak ditemukan di `hasil_tahap3/{p.name}`. "
            "Pastikan folder `hasil_tahap3` berada di sebelah `app.py`."
        )
    try:
        return joblib.load(p), None
    except Exception as exc:  # noqa: BLE001 - tampilkan penyebab apa pun ke pengguna
        import sklearn

        return None, (
            f"Model gagal dimuat ({type(exc).__name__}: {exc}). "
            f"Model dibuat dengan scikit-learn {SKLEARN_MODEL_VERSION}, sedangkan yang "
            f"terpasang sekarang {sklearn.__version__}. Pasang dependensi dengan "
            "`pip install -r requirements.txt`."
        )


def peringatan_versi() -> str | None:
    import sklearn

    if sklearn.__version__ != SKLEARN_MODEL_VERSION:
        return (
            f"scikit-learn terpasang {sklearn.__version__}, sedangkan model disimpan dengan "
            f"{SKLEARN_MODEL_VERSION}. Hasil prediksi bisa tidak valid. "
            "Jalankan `pip install -r requirements.txt` di lingkungan virtual baru."
        )
    return None


def validasi_input(nilai: dict) -> list[str]:
    """Memastikan 30 fitur lengkap dan sesuai data dictionary."""
    masalah = []
    for key in EXPECTED_FEATURES:
        f = FEATURES[key]
        v = nilai.get(key)
        if v is None:
            masalah.append(f"{f['label']} belum diisi.")
        elif f["kind"] == "num":
            if not (f["min"] <= v <= f["max"]):
                masalah.append(f"{f['label']} harus antara {f['min']} dan {f['max']}.")
        elif v not in f["options"]:
            masalah.append(f"Nilai {f['label']} tidak valid.")
    return masalah


def prediksi(model, nilai: dict):
    """Bentuk DataFrame 1 baris (urutan kolom = urutan saat pelatihan) lalu prediksi."""
    kolom = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))
    if set(kolom) != set(EXPECTED_FEATURES):
        raise ValueError("Daftar fitur model berbeda dengan 30 fitur pada formulir.")
    X = pd.DataFrame([{k: nilai[k] for k in kolom}], columns=kolom)
    for k in kolom:
        if FEATURES[k]["kind"] in ("ord", "num"):
            X[k] = X[k].astype("int64")
    kelas = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    kelas_model = list(model.classes_)
    p_lulus = float(proba[kelas_model.index(1)])  # 1 = Lulus
    p_tidak = float(proba[kelas_model.index(0)])  # 0 = Tidak Lulus
    return kelas, p_lulus, p_tidak


# --------------------------------------------------------------------------
# State formulir
# --------------------------------------------------------------------------
def wkey(key: str) -> str:
    return f"in_{key}"


def init_state():
    for key, f in FEATURES.items():
        st.session_state.setdefault(wkey(key), f["default"])


def isi_demo():
    for key, f in FEATURES.items():
        st.session_state[wkey(key)] = f["demo"]
    st.session_state.pop("hasil", None)


def reset_form():
    for key, f in FEATURES.items():
        st.session_state[wkey(key)] = f["default"]
    st.session_state.pop("hasil", None)


def render_input(f: dict):
    k = wkey(f["key"])
    if f["kind"] == "num":
        st.number_input(f["label"], min_value=f["min"], max_value=f["max"], step=1,
                        key=k, help=f["desc"])
    else:
        opts = list(f["options"])
        st.selectbox(f["label"], opts, key=k, help=f["desc"],
                     format_func=lambda v, o=f["options"]: o[v])
    st.caption(f["desc"])


# --------------------------------------------------------------------------
# Halaman
# --------------------------------------------------------------------------
def header():
    st.markdown(
        """
        <div class="hero">
          <span class="badge">KELOMPOK 8 · MACHINE LEARNING</span>
          <h1>Prediksi Status Kelulusan Siswa</h1>
          <p>Menggunakan Algoritma Decision Tree — Student Performance (Bahasa Portugis)</p>
          <div class="inst">Universitas Maritim Raja Ali Haji</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tampil_hasil(h: dict):
    lulus = h["kelas"] == 1
    css = "lulus" if lulus else "tidak"
    status = "LULUS" if lulus else "TIDAK LULUS"
    ringkas = (
        "Berdasarkan 30 fitur yang dimasukkan, model memperkirakan siswa ini mencapai nilai akhir "
        "Bahasa Portugis minimal 10 (G3 ≥ 10)."
        if lulus
        else "Berdasarkan 30 fitur yang dimasukkan, model memperkirakan siswa ini mendapat nilai akhir "
        "Bahasa Portugis di bawah 10 (G3 < 10)."
    )
    st.markdown(
        f"""
        <div class="hasil {css}">
          <div class="lbl">HASIL PREDIKSI · MATA PELAJARAN BAHASA PORTUGIS</div>
          <div class="status">{status}</div>
          <div class="ring">{ringkas}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Estimasi peluang Lulus", f"{h['p_lulus'] * 100:.1f}%")
    c2.metric("Estimasi peluang Tidak Lulus", f"{h['p_tidak'] * 100:.1f}%")
    st.progress(min(max(h["p_lulus"], 0.0), 1.0), text="Proporsi peluang Lulus")
    st.info(
        "Angka di atas adalah **estimasi model**, bukan jaminan bahwa prediksi pasti benar. "
        "Prediksi ini menyangkut status kelulusan **mata pelajaran Bahasa Portugis** menurut definisi "
        "target penelitian, bukan penentuan kelulusan SMA secara keseluruhan, dan hanya alat bantu "
        "skrining awal."
    )
    st.button("Prediksi Baru (Reset Formulir)", on_click=reset_form, key="btn_baru")


def tab_prediksi(model, error_model):
    st.markdown(
        '<div class="notice"><b>Catatan:</b> aplikasi ini memprediksi <b>status kelulusan mata pelajaran '
        "Bahasa Portugis</b> (Lulus bila nilai akhir G3 ≥ 10), bukan kelulusan SMA secara keseluruhan. "
        "Data yang Anda isi tidak disimpan.</div>",
        unsafe_allow_html=True,
    )
    if error_model:
        st.error(error_model)
        return
    warn = peringatan_versi()
    if warn:
        st.warning(warn)

    init_state()
    top1, top2, _ = st.columns([1.2, 1, 3])
    top1.button("Isi Contoh Data Demo", on_click=isi_demo, width="stretch",
                help="Mengisi formulir dengan sampel pertama data uji pada Notebook Tahap 3.")
    top2.button("Reset Formulir", on_click=reset_form, width="stretch")

    for sec in SECTIONS:
        with st.container(border=True):
            st.subheader(sec["title"])
            cols = st.columns(2, gap="large")
            for i, f in enumerate(sec["features"]):
                with cols[i % 2]:
                    render_input(f)

    if st.button("Prediksi Status Siswa", type="primary", width="stretch"):
        nilai = {k: st.session_state.get(wkey(k)) for k in EXPECTED_FEATURES}
        masalah = validasi_input(nilai)
        if masalah:
            st.session_state.pop("hasil", None)
            st.error("Input belum valid:\n\n" + "\n".join(f"- {m}" for m in masalah))
        else:
            try:
                kelas, p_lulus, p_tidak = prediksi(model, nilai)
                st.session_state["hasil"] = dict(kelas=kelas, p_lulus=p_lulus, p_tidak=p_tidak)
            except Exception as exc:  # noqa: BLE001
                st.session_state.pop("hasil", None)
                st.error(f"Prediksi gagal dijalankan: {type(exc).__name__}: {exc}")

    if "hasil" in st.session_state:
        st.divider()
        tampil_hasil(st.session_state["hasil"])


def baca_csv(path: Path):
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None


def tab_info():
    st.subheader("Tentang Proyek dan Model")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
**Dataset**
- *Student Performance* dari UCI Machine Learning Repository (Cortez, 2008), berkas `student-por.csv` (mata pelajaran Bahasa Portugis).
- 649 siswa, 33 kolom asli, 30 fitur prediktor (13 numerik, 17 kategorikal).
- Target: **Lulus** bila nilai akhir G3 ≥ 10, **Tidak Lulus** bila G3 < 10. Kolom G1, G2, dan G3 tidak dipakai sebagai fitur.
- Kelas tidak seimbang: Lulus 84,59% dan Tidak Lulus 15,41%.
            """
        )
    with c2:
        st.markdown(
            """
**Model**
- Model utama: **Decision Tree Classifier** (Pipeline Scikit-learn: pra-pemrosesan + pohon keputusan).
- **Logistic Regression** sebagai model pembanding.
- **Dummy Classifier** (kelas mayoritas) sebagai baseline.
- Dalam metrik evaluasi proyek, kelas positif adalah *Tidak Lulus*.
- Pada aplikasi ini model hanya dipakai untuk prediksi, tidak dilatih ulang.
            """
        )

    st.subheader("Hasil Evaluasi")
    uji = baca_csv(HASIL_UJI_PATH)
    cv = baca_csv(HASIL_CV_PATH)
    if uji is not None:
        st.markdown("**Data uji (130 siswa)**")
        st.dataframe(uji, hide_index=True, width="stretch")
    if cv is not None:
        st.markdown("**Nested cross-validation** (rata-rata ± simpangan baku)")
        st.dataframe(cv, hide_index=True, width="stretch")
    if uji is None and cv is None:
        st.caption("Berkas hasil evaluasi tidak ditemukan di folder `hasil_tahap3`.")

    st.subheader("Keterbatasan")
    st.markdown(
        """
- Hasil evaluasi menunjukkan model **masih memiliki keterbatasan**; pada data uji, F1-score kelas Tidak Lulus Decision Tree hanya sekitar 0,21.
- Decision Tree **bukan** model terbaik pada seluruh evaluasi: pada nested cross-validation, Logistic Regression memperoleh F1-score lebih tinggi (0,486 dibanding 0,452).
- Ketidakseimbangan kelas membuat akurasi saja kurang bermakna; baseline Dummy sudah mencapai akurasi sekitar 85% tanpa mengenali satu pun siswa Tidak Lulus.
- Data berasal dari dua sekolah di Portugal. Hasil menunjukkan asosiasi, bukan sebab-akibat, dan belum tentu berlaku di sekolah lain.
- Prediksi hanyalah **alat bantu skrining awal**, bukan penentu keputusan akademik.
        """
    )


def main():
    header()
    model, error_model = muat_model(str(MODEL_PATH))
    t1, t2 = st.tabs(["Prediksi", "Informasi dan Keterbatasan Model"])
    with t1:
        tab_prediksi(model, error_model)
    with t2:
        tab_info()
    st.markdown(
        '<div class="foot">Kelompok 8 — Machine Learning · Universitas Maritim Raja Ali Haji · '
        "Proyek PjBL: Prediksi Kelulusan Siswa SMA Menggunakan Decision Tree</div>",
        unsafe_allow_html=True,
    )


main()
