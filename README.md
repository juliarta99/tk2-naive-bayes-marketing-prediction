# Prediksi Kesuksesan Pemasaran Produk — Naive Bayes

Tugas Kelompok 2 Metode Pendukung Keputusan, mata kuliah Pemodelan dan Simulasi.

## Struktur
| Berkas | Isi |
|---|---|
| `Naive_Bayes_Pemasaran.ipynb` | Seluruh tahapan: data, preprocessing, perhitungan prior/likelihood/posterior, verifikasi scikit-learn, evaluasi (LOOCV, sensitivitas α), penyimpanan model, grafik & diagram |
| `model/model_naive_bayes.pkl` | Model hasil pelatihan (dibuat oleh notebook) |
| `app.py` | Aplikasi simulasi Streamlit, hanya memuat pickle (tidak melatih ulang) |
| `output/` | Tabel CSV, grafik, dan diagram dari notebook |

## Alur pemakaian
```bash
pip install -r requirements.txt
jupyter notebook Naive_Bayes_Pemasaran.ipynb   # jalankan semua sel -> model/model_naive_bayes.pkl
streamlit run app.py                           # aplikasi memakai model pickle
```

Jika data latih atau nilai α diubah, ubah di notebook lalu jalankan ulang semua sel agar pickle diperbarui.

## Isi pickle
Berkas pickle berisi `dict` Python (bukan objek kelas), yaitu: domain atribut, prior, frekuensi,
likelihood, nilai α, data latih, langkah preprocessing, dan ringkasan evaluasi. Karena itu aplikasi
tidak perlu mengimpor kode notebook untuk memuatnya.

> Catatan: hanya muat berkas pickle dari sumber yang dipercaya.
