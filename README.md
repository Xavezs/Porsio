# Porsio

Porsio mengenali 13 jenis makanan dari foto dan menghitung estimasi gizi berdasarkan porsi yang kamu masukkan. Tampilannya pakai React, API-nya pakai FastAPI, dan modelnya MobileNetV2.

## Cara menjalankan

Butuh Python 3.11/3.12 dan Node.js 22.12 atau lebih baru. Unduh lewat **Code → Download ZIP**, ekstrak, lalu buka PowerShell di folder proyek.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
.\.venv\Scripts\python.exe -m uvicorn foodproject.api:app
```

Buka **http://127.0.0.1:8000**. Unggah foto JPG/PNG, cek hasil prediksi, lalu masukkan berat porsi. Untuk nasi Padang, masukkan berat nasi dan lauk satu per satu.

## Hasil model

Pada 870 foto uji, MobileNetV2 fine-tuned mendapat akurasi **86,44%** dan macro-F1 **86,17%**.

[Grafik perbandingan tiga model](artifacts/comparison) · [Confusion matrix](artifacts/final_test/confusion_matrix.png)

`artifacts/` berisi hasil training. `app_bundle/` menyimpan model dan data gizi yang dipakai aplikasi. `comparison/` berisi grafik perbandingan, dan `final_test/` berisi hasil evaluasi model akhir.

## Training ulang

Buka [notebook](Training_Colab_Simple.ipynb) di Colab, aktifkan GPU, lalu jalankan sel dari atas. Siapkan ZIP proyek dan [ZIP dataset dari Kaggle](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification). Atur lokasi dataset di bagian **Dataset dan GPU**.
