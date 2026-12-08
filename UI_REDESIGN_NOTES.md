# Catatan redesign UI

Menjalankan: `pip install -r requirements.txt` lalu `streamlit run app/streamlit_app.py`

## File yang diubah
- app/streamlit_app.py
- .streamlit/config.toml
- UI_REDESIGN_NOTES.md

## Tidak diubah
src/, scripts/, notebooks/, models/, results/, data/, assets/, app/assets/, app/interpretasi.py, requirements.

## Perubahan
- Navigasi: 4 tab. "Eksplorasi Topik" digabung ke tab Dashboard Topik.
- Lebar sidebar hanya dipaksa saat terbuka.
- Palet baru, judul kartu membungkus, panel gelap.
- Evaluasi: urutan s4, s1, s2, s3; grid 3 kolom; interpretasi per kalimat; grafik dari assets/dark_figures dengan judul "Skenario" dipotong saat ditampilkan.

## Belum diuji
Aplikasi belum dijalankan (Streamlit tidak tersedia di lingkungan pengerjaan).
