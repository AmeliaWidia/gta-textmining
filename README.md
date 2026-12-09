# Topic Modelling Komentar YouTube tentang GTA VI Setelah Perilisan

Final Project mata kuliah **Text Mining**, S1 Sains Data, Institut Teknologi Sepuluh Nopember.
Kategori: **Text Clustering / Topic Modelling**.

Project ini mengelompokkan komentar YouTube tentang *Grand Theft Auto VI* yang ditulis setelah game
dirilis (19 November 2026) untuk menemukan topik yang dibicarakan penonton, lalu melihat topik mana yang
paling disetujui penonton berdasarkan jumlah like. Komentar berbahasa Inggris dan Indonesia dianalisis
secara terpisah.

## Anggota dan pembagian tugas

| Nama | NRP | Tahapan | Skenario pengujian |
| --- | --- | --- | --- |
|  |  | Pengumpulan data (scraping) dan preprocessing | S1: variasi preprocessing (lengkap vs tanpa stemming vs filter >= 5 kata vs tanpa normalisasi slang) |
|  |  | Representasi teks / ekstraksi fitur | S2: BoW vs TF-IDF vs sentence embeddings |
|  |  | Pemodelan clustering dan topic modelling | S3: K-Means (TF-IDF), K-Means (embeddings), LDA, BERTopic |
|  |  | Evaluasi, analisis hasil, dan prototipe Streamlit | S4: variasi jumlah cluster k = 3 sampai 15 |

## Struktur folder

```
├── app/streamlit_app.py           # prototipe Streamlit
├── data/
│   ├── resources/                 # kamus slang + stopword Indonesia
│   ├── video_list.csv             # daftar video sumber (dibuat di notebook 01)
│   ├── raw/                       # hasil scraping mentah + log scraping
│   └── processed/                 # hasil preprocessing per bahasa
├── models/<en|id>/                # model final + word cloud (dibuat notebook 04)
├── notebooks/
│   ├── 01_scraping.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_skenario_pengujian.ipynb
│   └── 04_model_final_analisis.ipynb
├── results/                       # tabel dan grafik skenario untuk laporan
├── scripts/                       # script scraping dan preprocessing (CLI)
└── src/                           # preprocessing.py, modeling.py, scenarios.py
```

## Cara menjalankan

### 1. Instalasi

```bash
pip install -r requirements.txt
```

Di Google Colab: upload/clone repository, `%cd` ke foldernya, lalu jalankan perintah yang sama.
Untuk notebook 03 dan 04 gunakan runtime GPU (Runtime > Change runtime type > T4 GPU) agar
perhitungan sentence embeddings cepat.

### 2. API key YouTube

1. Buka Google Cloud Console, buat project, aktifkan **YouTube Data API v3**.
2. Buat API key (APIs & Services > Credentials > Create credentials > API key).
3. Salin `.env.example` menjadi `.env`, lalu isi `YT_API_KEY=...`.

### 3. Urutan pengerjaan

| Langkah | Notebook / perintah | Hasil |
| --- | --- | --- |
| 1. Cari video | `python scripts/find_videos.py` | `data/video_candidates.csv` |
| 2. Pilih video (manual) | edit lalu simpan sebagai `data/video_list.csv` | daftar video final |
| 3. Scraping | `python scripts/scrape_comments.py` | `data/raw/comments_raw.csv` |
| 4. Preprocessing + EDA | `notebooks/02_preprocessing_eda.ipynb` | `data/processed/comments_en.csv`, `comments_id.csv` |
| 5. Skenario pengujian | `notebooks/03_skenario_pengujian.ipynb` (jalankan untuk `en` dan `id`) | `results/` |
| 6. Model final | `notebooks/04_model_final_analisis.ipynb` (untuk `en` dan `id`) | `models/en`, `models/id` |
| 7. Aplikasi | `streamlit run app/streamlit_app.py` | prototipe |

Langkah 1-3 juga bisa dijalankan dari `notebooks/01_scraping.ipynb`.

## Dataset

- **Sumber:** komentar utama (top-level) video YouTube tentang GTA VI, diambil dengan YouTube Data API v3.
- **Kriteria:** video diunggah dan komentar ditulis pada/setelah 19 November 2026.
- **Periode scraping:** (isi tanggal, lihat `data/raw/scrape_log.csv`).
- **Jumlah data:** (isi dari `data/processed/preprocessing_stats.csv`).
- **Etika:** nama/username komentator tidak disimpan; hanya teks, tanggal, dan jumlah like.

## Atribusi

- Kamus slang Indonesia: N. A. Salsabila, Y. A. Winatmoko, A. A. Septiandri, A. Jamal (2018),
  *Colloquial Indonesian Lexicon*, https://github.com/nasalsabila/kamus-alay
- Stopword Indonesia: https://github.com/stopwords-iso/stopwords-id dan daftar stopword Sastrawi
- Stemming Indonesia: Sastrawi (https://github.com/har07/PySastrawi)
- Lemmatization Inggris: simplemma (https://github.com/adbar/simplemma)
- Topic modelling: BERTopic (M. Grootendorst, 2022), https://github.com/MaartenGr/BERTopic
- Sentence embeddings: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers)

## Catatan revisi tampilan (sidebar dan animasi)

- Background sidebar memakai `app/assets/sidebar.jpg` (gambar referensi baru), disisipkan sebagai data URI sehingga tampil sama saat dijalankan lokal maupun di Streamlit Community Cloud. Background halaman utama (`app/assets/background.jpg`) tidak berubah.
- Animasi dibuat dengan CSS (`transition` dan `@keyframes`): hover kartu, fade-in statistik, hover dan indikator halaman aktif pada navigasi, serta glow background yang sangat halus. Animasi otomatis nonaktif bila sistem pengguna meminta *reduced motion*.
- Count-up angka statistik memakai skrip kecil yang hanya mengubah teks tampilan sementara; nilai akhir selalu sama dengan nilai hasil perhitungan Python.
- Modal (`st.dialog`) hanya muncul setelah tombol ditekan: "Lihat rincian topik" (Dashboard) dan "Penjelasan metrik evaluasi" (Evaluasi Model).
- Tidak ada perubahan pada data, preprocessing, model, parameter, metrik, grafik, maupun fitur Input & Prediksi.

## Catatan revisi Tahap 1 dan Tahap 2

**Validasi upload CSV**
- Batas `MAX_UPLOAD_ROWS = 2000` baris data per file (header tidak dihitung). File lebih dari batas ditolak utuh, tidak dipotong, dan tidak diteruskan ke preprocessing maupun prediksi.
- Peringatan batas upload tampil di bagian Upload CSV sebelum file dipilih.
- Pemeriksaan berurutan: jumlah baris, file kosong, lalu keberadaan kolom komentar (nama kolom mengandung `comment`, `komentar`, `text`, `teks`, `review`, `content`, `body`, `message`, atau `pesan`).
- Batas ini mengurangi risiko penggunaan memori berlebih, tetapi tidak menjamin aplikasi bebas dari crash.

**Tampilan**
- Saat sidebar ditutup, ruangnya dilepas sehingga konten utama berada di tengah (lebar sidebar hanya dipaksa saat sidebar terbuka).
- Judul kartu dan label metrik boleh turun baris, tanpa ellipsis. Angka tidak dipecah.
- Halaman Evaluasi: bagian Penentuan Jumlah Cluster tampil pertama; judul tanpa awalan "Skenario"; interpretasi berupa poin; tiga kartu temuan sejajar satu baris.
- Grafik hasil eksperimen (PNG berlatar putih) ditampilkan dengan latar gelap hanya pada sisi tampilan. Berkas di `results/figures/` tidak diubah.
- Warna selain latar putih tidak diubah.
