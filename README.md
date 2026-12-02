# Monitoring & Prediksi Kerusakan Mesin Jet NASA C-MAPSS

Sistem pemantauan kesehatan mesin turbofan berbasis *machine learning* menggunakan dataset **NASA C-MAPSS (FD001)**. Sistem membaca data sensor mesin siklus demi siklus, lalu:

- **mengklasifikasikan status mesin** menjadi `NORMAL`, `WASPADA`, atau `KRITIS`,
- **memprediksi sisa umur pakai (RUL / *Remaining Useful Life*)**,
- **menghitung skor kesehatan per komponen** (High Pressure Compressor, Fan, Turbine),
- **menampilkan hasilnya** lewat output terminal maupun GUI desktop.

## Daftar Isi

- [Fitur](#fitur)
- [Struktur Proyek](#struktur-proyek)
- [Dataset & Label](#dataset--label)
- [Instalasi](#instalasi)
- [Cara Penggunaan](#cara-penggunaan)
- [Arsitektur](#arsitektur)
- [Model yang Tersedia](#model-yang-tersedia)
- [Komponen & Skor Kesehatan](#komponen--skor-kesehatan)
- [Dashboard 3D (Prototipe)](#dashboard-3d-prototipe)
- [Catatan](#catatan)

## Fitur

- Preprocessing otomatis: hitung RUL, buat label status, dan seleksi sensor berdasarkan korelasi dengan RUL.
- Pelatihan beberapa model lewat satu perintah (SVM, Random Forest, Ridge, Linear Regression).
- Simulasi data *streaming* (`ReplayStream`) yang memutar ulang data satu mesin per siklus.
- Skor kesehatan per komponen berbasis simpangan sensor dari baseline mesin sehat (satuan σ).
- GUI Tkinter dengan 3 grafik sensor *real-time* dan indikator status berwarna.
- Prototipe dashboard 3D berbasis web (Three.js).

## Struktur Proyek

```
projek_riyal/
├── app.py                  # GUI Tkinter: grafik sensor + status mesin
├── bridge.py               # Penghubung data sensor -> model klasifikasi -> GUI
├── main.py                 # Mode terminal: status, RUL, dan skor komponen
├── main_train.py           # Entry point pelatihan model
├── hitung_baseline.py      # Menghitung baseline sensor mesin sehat
│
├── core/                   # Domain: komponen mesin & status kesehatan
│   ├── enums.py            #   HealthStatus (NORMAL / WASPADA / KRITIS)
│   ├── components.py       #   Kelas dasar Component (abstract)
│   └── parts.py            #   HighPressureCompressor, Fan, Turbine
│
├── framework/
│   └── experiments.py      # Wrapper model: ClassificationModels, RegressionExperiment
│
├── plugins/
│   └── ReplayStream.py     # Pemutar ulang data sensor per siklus
│
├── training/
│   ├── preprocessing.py    # TurbofanPreprocessor: load, RUL, label, seleksi sensor, EDA
│   ├── base.py             # BaseTrainer, ClassificationTrainer, RegressionExperiment
│   └── train_models.py     # SVM, Random Forest, Ridge, Linear + registry TRAINERS
│
├── dataset/
│   ├── train_FD001.txt     # Data latih C-MAPSS FD001
│   └── test_FD001.txt      # Data uji C-MAPSS FD001
│
├── artifacts/              # Model, scaler, dan baseline hasil training (.joblib / .json)
├── hasil_preprocessing/    # selected_features.json, sensor_dihapus.csv, grafik EDA
└── coba_gui/               # Prototipe dashboard 3D (HTML)
```

## Dataset & Label

Proyek ini memakai subset **FD001** dari dataset C-MAPSS (*Commercial Modular Aero-Propulsion System Simulation*) milik NASA. Setiap baris berisi `unit`, `cycle`, 3 setelan operasi (`op1`–`op3`), dan 21 sensor (`s1`–`s21`).

RUL dihitung per mesin sebagai `siklus_maksimum - siklus_saat_ini`, lalu diubah menjadi label status:

| Status  | Label | Kondisi RUL      |
| ------- | :---: | ---------------- |
| NORMAL  |   0   | RUL > 80 siklus  |
| WASPADA |   1   | 30 < RUL ≤ 80    |
| KRITIS  |   2   | RUL ≤ 30 siklus  |

**Seleksi sensor.** Sensor dibuang jika variansnya hampir nol atau korelasinya dengan RUL kurang dari 0,2 (`|corr| < 0.2`). Dari 21 sensor, 14 sensor dipertahankan:

```
s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21
```

Sensor yang dibuang: `s1, s5, s6, s10, s16, s18, s19` (lihat `hasil_preprocessing/`).

## Instalasi

**Prasyarat:** Python 3.10 atau lebih baru. Tkinter biasanya sudah termasuk di instalasi Python (di Linux mungkin perlu `sudo apt install python3-tk`).

```bash
# 1. Clone repositori
git clone https://github.com/Adhisty44/monitoring-and-prediction-system-fault-for-NASA-CMAPSS-Jet-Engine.git
cd monitoring-and-prediction-system-fault-for-NASA-CMAPSS-Jet-Engine

# 2. (Opsional) buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Pasang dependensi
pip install pandas numpy scikit-learn joblib matplotlib seaborn
```

## Cara Penggunaan

Jalankan semua perintah dari folder root proyek, karena path file bersifat relatif.

### 1. Latih model

```bash
python main_train.py                    # latih semua model
python main_train.py --model svm        # atau pilih satu: svm | random_forest | ridge | linear
```

Hasilnya disimpan ke folder `artifacts/`:

| Model         | File model                  | File scaler                    |
| ------------- | --------------------------- | ------------------------------ |
| SVM           | `svm_status.joblib`         | `svm_scaler.joblib`            |
| Random Forest | `random_forest_status.joblib` | `random_forest_scaler.joblib` |
| Ridge         | `ridge_rul.joblib`          | `ridge_rul_scaler.joblib`      |
| Linear        | `linear_rul.joblib`         | `linear_rul_scaler.joblib`     |

Saat training, daftar sensor terpilih ikut diperbarui di `hasil_preprocessing/selected_features.json`.

### 2. Hitung baseline sensor

```bash
python hitung_baseline.py
```

Menghitung rata-rata, simpangan baku, dan arah degradasi tiap sensor dari data mesin sehat (RUL > 100), lalu menyimpannya ke `artifacts/baseline.json`. Baseline ini dipakai untuk skor kesehatan komponen dan grafik σ di GUI.

### 3a. Mode terminal

```bash
python main.py
```

Memutar ulang data seluruh mesin pada `train_FD001.txt` dan mencetak untuk setiap siklus: status mesin, prediksi RUL, estimasi siklus menuju fase Waspada/Kritis, serta skor kesehatan tiap komponen. Contoh bentuk keluaran:

```
unit   1 | siklus  42 | mesin: normal   | RUL: 131.2 | ke waspada:  51 siklus | ke kritis: 101 siklus | High Pressure Compressor: 0.93 | Fan: 0.95 | Turbine: 0.91
```

> `main.py` memerlukan `svm_status.joblib`, `svm_scaler.joblib`, `ridge_rul.joblib`, dan `ridge_rul_scaler.joblib`.

### 3b. Mode GUI

```bash
python app.py
```

- Pilih **Unit Mesin** (1–100), lalu tekan **Mulai**, **Jeda**, atau **Reset**.
- Tiga panel grafik menampilkan simpangan sensor dari baseline sehat dalam satuan σ (naik berarti kondisi memburuk). Sensor tiap panel bisa diganti lewat dropdown.
- Label di pojok kanan atas menunjukkan siklus berjalan dan status mesin: hijau (NORMAL), oranye (WASPADA), merah (KRITIS).

GUI memakai model SVM jika tersedia; jika tidak, memakai model `*_status.joblib` pertama yang ditemukan di `artifacts/`.

## Arsitektur

Proyek ini disusun dengan prinsip OOP (abstraksi, pewarisan, polimorfisme):

```
 ReplayStream ──► Bridge / main.py ──► ClassificationModels ──► HealthStatus
 (data sensor)         │               RegressionExperiment  ──► RUL
                       │
                       └──────────► Component.evaluate() ────► skor kesehatan
                                    (HPC, Fan, Turbine)
```

- **`training/`**: `BaseTrainer` (abstract) menulis alur training sekali (preprocessing → scaling → fit → simpan). Subclass hanya mendefinisikan model dan nama file. Semua trainer dipanggil dengan cara yang sama lewat registry `TRAINERS`.
- **`framework/`**: `Experiment` (abstract) memuat model dan scaler, menyiapkan fitur, lalu `ClassificationModels` dan `RegressionExperiment` mengimplementasikan `predict()`.
- **`core/`**: `Component` (abstract) menghitung skor kesehatan dan mengubahnya menjadi status. Tiap komponen mesin adalah subclass dengan daftar sensornya sendiri.
- **`plugins/`**: sumber data bisa diganti, selama menyediakan `read()` dan `reset()`.

## Model yang Tersedia

| Nama            | Tipe       | Algoritma                                            | Target                |
| --------------- | ---------- | ---------------------------------------------------- | --------------------- |
| `svm`           | Klasifikasi | `LinearSVC` (`class_weight="balanced"`)              | Status (0 / 1 / 2)    |
| `random_forest` | Klasifikasi | `RandomForestClassifier` (200 pohon, `max_depth=15`) | Status (0 / 1 / 2)    |
| `ridge`         | Regresi    | `Ridge` (`alpha=10.0`)                               | RUL                   |
| `linear`        | Regresi    | `LinearRegression`                                   | RUL                   |

Seluruh model memakai `StandardScaler` dan `random_state=42`.

## Komponen & Skor Kesehatan

Skor kesehatan tiap komponen bernilai 0 sampai 1 dan dihitung dari rata-rata simpangan sensor yang memburuk (dalam σ) terhadap baseline sehat, dibatasi pada 3σ:

```
skor = 1 − min( rata-rata(max(0, z)) / 3 , 1 )
```

| Komponen                 | Sensor           |
| ------------------------ | ---------------- |
| High Pressure Compressor | s3, s7, s11, s12 |
| Fan                      | s8, s13, s15     |
| Turbine                  | s4, s20, s21     |

Status komponen: **NORMAL** jika skor ≥ 0,7, **WASPADA** jika 0,4 ≤ skor < 0,7, dan **KRITIS** jika skor < 0,4.

## Dashboard 3D (Prototipe)

`coba_gui/3d_c_mapss_turbofan_engine_dashboard.html` adalah prototipe antarmuka web (Three.js + Tailwind CSS) berisi visualisasi 3D mesin turbofan, *exploded view*, dan pilihan skenario siklus. Buka langsung di browser (perlu internet untuk memuat library dari CDN). Dashboard ini masih memakai **profil simulasi** dan belum terhubung ke model Python.

## Catatan

- Folder `artifacts/` sudah berisi model hasil training. File `random_forest_status.joblib` berukuran sekitar 59 MB.
- Jika dataset atau daftar sensor berubah, jalankan ulang `main_train.py` lalu `hitung_baseline.py` agar model dan baseline tetap konsisten.
- `main.py` dan `app.py` saat ini memutar ulang data **latih** (`train_FD001.txt`) sebagai simulasi *streaming*, bukan data sensor langsung dari mesin.

## Sumber Data

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository.
