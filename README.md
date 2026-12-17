# Telco Monthly Charges Predictor

Aplikasi Streamlit untuk memperkirakan `MonthlyCharges` menggunakan model Linear Regression dari dataset Telco yang digunakan pada Praktikum 5.

## Dataset

Gunakan `dqlab_telco_regresi_ready.csv` sebagai dataset pemodelan. File ini merupakan versi siap-regresi yang dipakai pada Praktikum 5 (6.944 baris, 11 kolom). File sumber awal `dqlab_telco_final.csv` digunakan untuk memeriksa arti/pemetaan kategori, bukan sebagai input training aplikasi.

## Model

- Algoritma: Linear Regression.
- Target: `MonthlyCharges`.
- Fitur: `tenure`, `PhoneService`, `StreamingTV`, `InternetService`, `PaperlessBilling`.
- Pembagian data: 80% training dan 20% testing, `random_state=42`.
- Preprocessing: `StandardScaler` hanya untuk `tenure`; empat fitur biner diteruskan sebagai kode 0/1.
- Preprocessing dan estimator disimpan sebagai satu `Pipeline` dengan Joblib.
- Pemetaan kategori: `No = 0`, `Yes = 1` untuk empat fitur biner yang digunakan.

## 1. Training di Google Colab

1. Buka `train_model_colab.ipynb` menggunakan Google Colab.
2. Jalankan setiap cell dari atas ke bawah.
3. Saat diminta, unggah `dqlab_telco_regresi_ready.csv`.
4. Notebook akan memvalidasi kolom, melatih model, mengevaluasi MAE/RMSE/R², mencatat versi library, dan membuat `model_artifacts.zip`.
5. Unduh dan ekstrak `model_artifacts.zip`.
6. Letakkan `monthly_charges_pipeline.joblib` dan `model_metadata.json` pada folder `models/` di proyek ini. Simpan juga `test_predictions.csv` untuk bukti evaluasi.
7. Gunakan `requirements.txt` yang dihasilkan notebook agar versi scikit-learn, NumPy, pandas, dan joblib sesuai dengan environment training. Jangan mengganti versi scikit-learn setelah model disimpan tanpa melatih ulang model.

## 2. Menjalankan aplikasi secara lokal

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## 3. Deployment Streamlit Community Cloud

1. Buat repository GitHub publik.
2. Unggah `app.py`, `requirements.txt`, `README.md`, folder `models/`, dan file proyek lainnya.
3. Pastikan folder `models/` memuat model dan metadata hasil training Colab.
4. Di Streamlit Community Cloud, pilih repository, branch, dan file utama `app.py`.
5. Deploy dan uji URL aplikasi yang diberikan.

## Skenario pengujian yang disarankan

| No. | Skenario | Data | Hasil yang diharapkan |
|---|---|---|---|
| 1 | Input normal | tenure 24; PhoneService Ya; StreamingTV Tidak; InternetService Ya; PaperlessBilling Ya | Prediksi ditampilkan |
| 2 | Tenure minimum | tenure 0 | Input diterima dan prediksi tampil |
| 3 | Tenure maksimum | tenure 72 | Input diterima dan prediksi tampil |
| 4 | Semua kategori 0 | Semua pilihan Tidak | Prediksi ditampilkan |
| 5 | Semua kategori 1 | Semua pilihan Ya | Prediksi ditampilkan |
| 6 | Input di luar rentang | tenure -1 atau 73 (uji validasi melalui fungsi/input alternatif) | Input ditolak |

Simpan tangkapan layar hasil uji dari aplikasi yang sudah online. Jangan menyatakan pengujian online selesai sebelum URL deployment benar-benar aktif dan skenario diuji.
