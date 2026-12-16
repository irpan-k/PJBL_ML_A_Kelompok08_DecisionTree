# Prediksi Kelulusan Siswa SMA (Lulus/Tidak Lulus) Menggunakan Decision Tree

Proyek PjBL mata kuliah Machine Learning, Kelompok 8 Kelas A (dosen pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom.), Universitas Maritim Raja Ali Haji.

Anggota:

1. Januar Suyasmin Saputra (ketua) - 2401020046
2. Jova Rifana - 2401020050
3. Rizka Sufianty - 2401020053
4. Irfan Kurniawan - 2401020055
5. Jian Safitri Wibowo - 2401020056

## Ringkasan

Model Decision Tree memprediksi apakah siswa mencapai nilai akhir mata pelajaran Bahasa Portugis minimal 10 (Lulus) atau kurang dari 10 (Tidak Lulus). **Ini bukan prediksi kelulusan SMA secara keseluruhan.** Dataset: Student Performance (UCI), 649 siswa, 30 fitur; G1, G2, dan G3 tidak dipakai sebagai fitur. Metode utama dibandingkan dengan Logistic Regression dan Dummy Classifier. Kelas Tidak Lulus (15,41% data) dijadikan kelas positif.

## Isi Repositori

| Berkas                     | Fungsi                                                              |
| -------------------------- | ------------------------------------------------------------------- |
| `Notebook Tahap 2.ipynb` | EDA dan keputusan pra-pemrosesan                                    |
| `Notebook Tahap 3.ipynb` | Pemodelan, tuning, evaluasi, nested CV, analisis, penyimpanan model |
| `student-por.csv`        | Dataset (pemisah titik koma), dibaca langsung oleh kedua notebook   |
| `data_dictionary.md`     | Deskripsi tiap kolom, sumber, dan lisensi dataset                   |
| `requirements.txt`       | Daftar pustaka beserta versinya                                     |
| `hasil_tahap3/`          | Dibuat otomatis oleh notebook Tahap 3 (lihat bagian Keluaran)       |

Kedua notebook membaca `student-por.csv` dari folder yang sama dengan notebook, jadi jangan memindahkannya ke subfolder tanpa mengubah `DATA_PATH` di sel pertama.

## Persyaratan

- Python 3.12 (versi yang kami uji), tanpa GPU.
- Pustaka pada `requirements.txt`: pandas 3.0.6, numpy 2.4.6, scikit-learn 1.9.1, matplotlib 3.10.9, seaborn 0.13.2, joblib 1.6.0.

## Cara Menjalankan

Kami menjalankan dan menguji kedua notebook ini di **Visual Studio Code** (ekstensi Python + Jupyter), bukan Google Colab. Notebook juga tetap bisa dibuka di Jupyter Notebook/JupyterLab biasa karena tidak memakai fitur khusus Colab.

```bash
# 1. Ambil repositori
git clone https://github.com/irpan-k/PJBL_ML_A_Kelompok08_DecisionTree.git
cd PJBL_ML_A_Kelompok08_DecisionTree

# 2. Buat lingkungan virtual
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Pasang pustaka
pip install -r requirements.txt
```

Lalu di VS Code:

1. Buka folder repositori ini (`File > Open Folder`).
2. Pastikan ekstensi **Python** dan **Jupyter** dari Microsoft sudah terpasang.
3. Buka `Notebook Tahap 2.ipynb`, lalu di kanan atas klik **Select Kernel** dan pilih interpreter dari `.venv` yang dibuat pada langkah 2.
4. Pastikan `student-por.csv` ada di folder yang sama dengan notebook, lalu jalankan dengan **Run All**.
5. Ulangi langkah 3-4 untuk `Notebook Tahap 3.ipynb` (bisa memakai kernel/.venv yang sama).

Jalankan notebook **berurutan**, dengan Run All dari sel paling atas:

| Urutan | Notebook                   | Perkiraan waktu                                                                                           |
| ------ | -------------------------- | --------------------------------------------------------------------------------------------------------- |
| 1      | `Notebook Tahap 2.ipynb` | beberapa detik                                                                                            |
| 2      | `Notebook Tahap 3.ipynb` | belum kami ukur secara pasti di tiap komputer, tapi sekitar 3-4 menit pada lingkungan uji kami (CPU saja) |

Waktu di atas bisa lebih lama atau lebih singkat di komputer lain. Sebagian besar waktu Tahap 3 terpakai untuk GridSearchCV (576 kombinasi dengan 5 lipatan) dan nested cross-validation. Notebook Tahap 3 membaca dataset sendiri, jadi tidak bergantung pada keluaran Tahap 2.

Alternatif tanpa membuka antarmuka (batas waktu per sel dimatikan agar sel panjang tidak terpotong), dijalankan dari terminal (termasuk terminal bawaan VS Code):

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  "Notebook Tahap 2.ipynb"
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  "Notebook Tahap 3.ipynb"
```

## Keluaran

Notebook Tahap 2 hanya menampilkan tabel dan grafik di notebook (tanpa menyimpan berkas). Notebook Tahap 3 membuat folder `hasil_tahap3/` berisi:

| Berkas                               | Isi                                                          |
| ------------------------------------ | ------------------------------------------------------------ |
| `model_decision_tree.joblib`       | Pipeline Decision Tree terbaik (pra-pemrosesan + model)      |
| `hiperparameter_terbaik.json`      | Hiperparameter terbaik Decision Tree dan Logistic Regression |
| `perbandingan_model_data_uji.csv`  | Metrik ketiga model pada data uji                            |
| `perbandingan_model_nested_cv.csv` | Metrik ketiga model pada nested cross-validation             |

## Angka Acuan untuk Memeriksa Hasil

Seluruh proses acak memakai `random_state=42`. Dengan versi pustaka di atas, hasil berikut seharusnya muncul kembali. Kelas positif: Tidak Lulus.

| Evaluasi             | Model               | F1             | Recall         | Precision      | ROC-AUC        |
| -------------------- | ------------------- | -------------- | -------------- | -------------- | -------------- |
| Data uji (130 siswa) | Decision Tree       | 0,205          | 0,200          | 0,211          | 0,684          |
| Data uji (130 siswa) | Logistic Regression | 0,295          | 0,450          | 0,220          | 0,623          |
| Nested CV            | Decision Tree       | 0,452 ± 0,075 | 0,610 ± 0,183 | 0,372 ± 0,055 | 0,744 ± 0,069 |
| Nested CV            | Logistic Regression | 0,486 ± 0,078 | 0,680 ± 0,112 | 0,379 ± 0,062 | 0,802 ± 0,056 |

Versi pustaka yang berbeda bisa menggeser angka sedikit.

## Memakai Model Tersimpan

Model menerima DataFrame berisi 30 kolom fitur (semua kolom kecuali `G1`, `G2`, `G3`). Urutan kolom hasil: `[Tidak Lulus, Lulus]`.

```python
import joblib
import pandas as pd

model = joblib.load("hasil_tahap3/model_decision_tree.joblib")
df = pd.read_csv("student-por.csv", sep=";")
X = df.drop(columns=["G1", "G2", "G3"])

p = model.predict_proba(X.iloc[[0]])[0]
print(f"Peluang Tidak Lulus = {p[0]:.2f}, Lulus = {p[1]:.2f}")
```

Muat model dengan versi scikit-learn yang sama dengan saat model disimpan (1.9.1).

## Catatan

- Hasil menunjukkan asosiasi pada data dua sekolah di Portugal, bukan sebab-akibat, dan tidak otomatis berlaku untuk sekolah lain.
- Model hanya alat bantu skrining, bukan penentu keputusan akademik siswa.
- Sumber dan lisensi dataset: lihat `data_dictionary.md` (CC BY 4.0).
- Penggunaan AI dideklarasikan pada Lembar Pernyataan Penggunaan AI yang dilampirkan pada laporan.

## Aplikasi Web Prediksi (Streamlit)

Folder ini juga berisi aplikasi web demonstrasi `app.py` yang memuat model tersimpan `hasil_tahap3/model_decision_tree.joblib` dan memprediksi status kelulusan **mata pelajaran Bahasa Portugis** (bukan kelulusan SMA secara keseluruhan). Aplikasi tidak melatih ulang model, tidak menyimpan data yang diisi pengguna, dan tidak memerlukan internet atau API key.

### Penting: versi scikit-learn harus 1.7.2

Model `.joblib` disimpan dengan **scikit-learn 1.7.2** (keluaran Notebook Tahap 3: `scikit-learn 1.7.2 | pandas 2.3.3 | numpy 2.3.5`). Bagian "Persyaratan" dan "Memakai Model Tersimpan" di atas menyebut 1.9.1, yang tidak sesuai dengan berkas model. Memuat model dengan 1.9.1 memunculkan `InconsistentVersionWarning` dan hasilnya tidak dijamin valid. Karena itu `requirements.txt` sekarang memakai versi 1.7.2 (dan pandas 2.3.3, numpy 2.3.5). Jika Notebook Tahap 3 dijalankan ulang dengan versi lain, model baru akan tersimpan dengan versi tersebut.

### Cara menjalankan (Windows, Command Prompt atau PowerShell)

```bat
:: 1. Masuk ke folder proyek
cd PJBL_ML_A_Kelompok08_DecisionTree

:: 2. Buat lingkungan virtual (Python 3.11 atau lebih baru, disarankan 3.12)
python -m venv .venv

:: 3. Aktifkan
::    Command Prompt:
.venv\Scripts\activate
::    PowerShell:   .venv\Scripts\Activate.ps1
::    (jika diblokir: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)

:: 4. Pasang dependensi
pip install -r requirements.txt

:: 5. Jalankan aplikasi
streamlit run app.py
```

Browser akan terbuka otomatis di `http://localhost:8501`. Hentikan dengan `Ctrl + C` di terminal.

### Cara memakai

1. Klik **Isi Contoh Data Demo** untuk mengisi sampel pertama data uji, atau isi 30 fitur pada bagian A, B, dan C.
2. Klik **Prediksi Status Siswa**.
3. Lihat status (LULUS / TIDAK LULUS) dan estimasi peluang. Untuk data demo, hasil yang diharapkan: Lulus sekitar 0,98 dan Tidak Lulus sekitar 0,02.
4. Klik **Prediksi Baru (Reset Formulir)** untuk memulai lagi.

Tab **Informasi dan Keterbatasan Model** merangkum dataset, model pembanding, hasil evaluasi, dan keterbatasan.

### Struktur tambahan

```text
app.py                  Aplikasi Streamlit
requirements.txt        Dependensi (scikit-learn dikunci 1.7.2)
.streamlit/config.toml  Tema warna (navy, krem, emas)
```
