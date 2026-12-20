# Tugas Kolaboratif Teknologi IoT — Kelas 5A (Edge & TinyML)
**Tugas Pemodelan P3 — Dataset D3 (*Gas Sensor Array Under Dynamic Gas Mixtures*)**

## Identitas
- **Kelas:** 5A (Edge, Embedded Rust, TinyML)
- **Tugas:** P3 — Regresi Konsentrasi Gas (CO, Metana, dan Etilena dalam ppm)
- **Dataset:** UCI Gas Sensor Array Under Dynamic Gas Mixtures (`DOI: 10.24432/C5WP4C`, Lisensi CC BY 4.0, Jordi Fonollosa 2015)
- **Target Board:** ESP32-S3 (`std` di atas ESP-IDF, OTA Managed Application v2)

## Struktur Berkas

```text
P3_D3_Regresi_IoT/
├── README.md
├── p3-d3-regresi-ota.zip          # Paket firmware Rust siap upload ke OTA Dashboard
├── Laporan_P3_D3_Overleaf.zip     # Paket LaTeX siap upload ke Overleaf
├── data/
│   ├── checksums.sha256           # Hash SHA-256 berkas mentah UCI D3
│   └── kartu_data_D3.md           # Kartu data hasil verifikasi mandiri (M1)
├── python/
│   ├── config.json                # Seluruh konfigurasi & seed (20262027)
│   ├── 01_cek_data_dan_kartu.py   # Verifikasi SHA-256 & pembuatan kartu data
│   ├── 02_latih_regresi_dan_ekspor.py # Training Ridge vs MLP int8 + ekspor Rust
│   └── serial_feeder_regresi.py   # Pengirim data uji via Serial USB (mode replay)
├── hasil/
│   ├── manifes_uji.json           # Manifes himpunan uji yang dibekukan
│   ├── metrik_ringkas.json        # MAE, RMSE, Bias, R2 (Ridge, MLP f32, MLP int8)
│   ├── skor_per_lipatan.csv       # Skor CV 5-lipatan blok waktu dengan jeda
│   ├── residu_prediksi.csv        # Data sebar prediksi vs acuan untuk grafik
│   ├── vektor_acuan.csv           # 100 vektor uji acuan Python vs papan
│   └── lingkungan.txt             # Versi Python & pustaka
├── firmware/
│   ├── ota-app.toml
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs                # Entrypoint OTA, uji 100 vektor, benchmark 1000x, serial replay
│       ├── inferensi.rs           # Modul inferensi murni int8 (terpisah dari jaringan)
│       └── model.rs               # Bobot int8 hasil bangkitan Python + 100 vektor acuan
└── laporan_overleaf/
    ├── main.tex
    ├── data/
    └── gnuplot/
```

## Cara Mengulang dari Awal (Reproduktibilitas)

1. **Verifikasi Dataset & Kartu Data:**
   ```bash
   python python/01_cek_data_dan_kartu.py
   ```
2. **Training Regresi, Kuantisasi `int8`, & Ekspor ke Rust:**
   ```bash
   python python/02_latih_regresi_dan_ekspor.py
   ```
3. **Deploy Firmware ke ESP32-S3 via OTA:**
   - Upload `p3-d3-regresi-ota.zip` di Dashboard OTA → **Build** → **Deploy OTA**.
4. **Kirim Data Uji Tambahan via Serial Feeder (Opsional):**
   ```bash
   python python/serial_feeder_regresi.py --port COM4 --kampanye co --samples 60
   ```
5. **Kompilasi Laporan PDF:**
   - Upload `Laporan_P3_D3_Overleaf.zip` ke Overleaf → isi Nama, NRP, Kelompok → **Recompile**.
