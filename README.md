# Prediksi Kesuksesan Pemasaran Produk dengan Naive Bayes

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)

Proyek ini merupakan implementasi metode klasifikasi Naive Bayes untuk memprediksi kesuksesan pemasaran produk pada tugas Kelompok 2 Metode Pendukung Keputusan, mata kuliah Pemodelan dan Simulasi. Studi kasus menggunakan 4 data latih dengan dua atribut prediktor, yaitu **Iklan** dan **Harga**, untuk memprediksi kelas target **Kesuksesan**. Seluruh proses pelatihan, verifikasi, dan evaluasi dilakukan pada notebook untuk menghasilkan berkas model pickle, sedangkan aplikasi Streamlit hanya memuat berkas pickle tersebut untuk keperluan simulasi tanpa melatih ulang model.

## Daftar Isi

- [Ringkasan Metode](#ringkasan-metode)
- [Struktur Folder](#struktur-folder)
- [Cara Instalasi dan Menjalankan](#cara-instalasi-dan-menjalankan)
- [Tangkapan Layar](#tangkapan-layar)
- [Ringkasan Hasil](#ringkasan-hasil)
- [Isi Berkas Pickle](#isi-berkas-pickle)
- [Catatan Keamanan](#catatan-keamanan)
- [Tim Pengembang](#tim-pengembang)

## Ringkasan Metode

### Klasifikasi Naive Bayes

Naive Bayes menghitung probabilitas posterior suatu kelas $C$ terhadap vektor fitur $X = (x_1, x_2, \dots, x_n)$ dengan asumsi independensi bersyarat antar fitur:

$$P(C \mid X) = \frac{P(C) \prod_{i=1}^{n} P(x_i \mid C)}{P(X)}$$

Keterangan:
- $P(C \mid X)$: probabilitas posterior kelas $C$ berdasarkan fitur $X$.
- $P(C)$: probabilitas prior kelas $C$.
- $P(x_i \mid C)$: probabilitas likelihood fitur $x_i$ terhadap kelas $C$.
- $P(X)$: probabilitas evidence (faktor normalisasi).

### Laplace Smoothing

Untuk menghindari masalah probabilitas nol (*zero-frequency problem*) ketika suatu kombinasi fitur dan kelas tidak muncul pada data latih, diterapkan Laplace smoothing dengan parameter $\alpha$:

$$P(x_i \mid C) = \frac{\text{count}(x_i, C) + \alpha}{\text{count}(C) + \alpha \cdot k_i}$$

Keterangan:
- $\text{count}(x_i, C)$: jumlah kemunculan nilai fitur $x_i$ pada kelas $C$.
- $\text{count}(C)$: jumlah total sampel pada kelas $C$.
- $\alpha$: parameter smoothing ($\alpha > 0$).
- $k_i$: jumlah nilai unik (domain) pada fitur ke-$i$.

## Struktur Folder

```text
tk2-naive-bayes-marketing-prediction/
├── docs/
│   └── screenshots/
│       └── .gitkeep
├── model/
│   └── model_naive_bayes.pkl
├── output/
│   ├── diagram_tahapan.png
│   ├── grafik_posterior.png
│   ├── grafik_sensitivitas_alpha.png
│   ├── likelihood_harga.csv
│   ├── likelihood_iklan.csv
│   ├── loocv.csv
│   ├── prediksi_laplace.csv
│   ├── prediksi_tanpa_smoothing.csv
│   └── sensitivitas_alpha.csv
├── Kelompok2_Naive_Bayes_Pemasaran.ipynb
├── README.md
├── app.py
└── requirements.txt
```

## Cara Instalasi dan Menjalankan

1. **Instalasi dependensi**

   ```bash
   pip install -r requirements.txt
   ```

2. **Menjalankan notebook pelatihan (membuat/memperbarui model pickle)**

   Jalankan seluruh sel (*Run All*) pada notebook agar berkas `model/model_naive_bayes.pkl` dan keluaran di folder `output/` terbentuk:

   ```bash
   jupyter notebook Kelompok2_Naive_Bayes_Pemasaran.ipynb
   ```

   Jika data latih atau nilai $\alpha$ diubah di dalam notebook, jalankan ulang seluruh sel agar berkas pickle ikut diperbarui.

3. **Menjalankan aplikasi simulasi Streamlit**

   ```bash
   streamlit run app.py
   ```

## Tangkapan Layar

### Halaman Simulasi Prediksi

![Tampilan Simulasi Prediksi](docs/screenshots/simulasi.png)

### Halaman Evaluasi Model

![Tampilan Evaluasi Model](docs/screenshots/evaluasi.png)

## Ringkasan Hasil

Berikut probabilitas posterior $P(\text{Berhasil} \mid X)$ untuk 6 kombinasi atribut **Iklan** dan **Harga**:

| Iklan | Harga | $P(\text{Berhasil} \mid X)$ |
| :--- | :--- | :---: |
| Ya | Rendah | 75,0% |
| Ya | Sedang | 85,7% |
| Ya | Tinggi | 60,0% |
| Tidak | Rendah | 25,0% |
| Tidak | Sedang | 40,0% |
| Tidak | Tinggi | 14,3% |

**Ringkasan Evaluasi:**
- Akurasi data latih: 100%
- Akurasi Leave-One-Out Cross-Validation (LOOCV): 50%

## Isi Berkas Pickle

Berkas pickle berisi `dict` Python (bukan objek kelas), yaitu: domain atribut, prior, frekuensi, likelihood, nilai $\alpha$, data latih, langkah preprocessing, dan ringkasan evaluasi. Karena itu aplikasi tidak perlu mengimpor kode notebook untuk memuatnya.

## Catatan Keamanan

Berkas `model/model_naive_bayes.pkl` menggunakan format serialisasi Python `pickle`. Modul `pickle` tidak aman terhadap data yang dimodifikasi secara berbahaya karena dapat mengeksekusi kode arbitrer saat proses deserialisasi. Hanya muat berkas pickle yang dihasilkan sendiri atau berasal dari sumber tepercaya.

## Tim Pengembang

| No | NIM | Nama | Peran |
| :---: | :--- | :--- | :--- |
| 1 | 2408561001 | Nayla Lareina Widyastuti Seregar | Narasi notebook: identitas, daftar isi, pengantar bagian, dan interpretasi hasil |
| 2 | 2408561004 | Si Ngurah Putu Juliarta | Ketua kelompok: koordinasi tugas, implementasi model dan aplikasi, review, serta integrasi (merge) seluruh branch |
| 3 | 2408561025 | I Wayan Yudhiastara Sudarmawan | Antarmuka aplikasi: panduan penggunaan, tooltip, dan interpretasi hasil di app.py |
| 4 | 2408561049 | I Gusti Ayu Titania Pramesti Maharani | Kerapian repositori: tema Streamlit, .gitignore, dan lisensi MIT |
| 5 | 2408561114 | I Putu Wahyu Eka Saputra | Dokumentasi README: metode, panduan instalasi, dan ringkasan hasil |
