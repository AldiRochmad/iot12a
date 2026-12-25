# Kartu Data D3 — Gas Sensor Array Under Dynamic Gas Mixtures

## K1. Identitas Himpunan Data
- **Nama Resmi:** Gas Sensor Array Under Dynamic Gas Mixtures
- **Tautan:** https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures
- **DOI:** 10.24432/C5WP4C
- **Lisensi:** CC BY 4.0 (Donatur: Jordi Fonollosa)
- **Tanggal Verifikasi:** 2026-12-20 14:40:35 UTC

## K2. Berkas, Ukuran, dan SHA-256

| Berkas | Ukuran (byte) | SHA-256 |
|---|---:|---|
| `ethylene_CO.txt` | 642,945,087 | `eb979ebf40f22bb7206b4fdd335fad6da51ad0289d2a37fdb1fff2f6e425487e` |
| `ethylene_methane.txt` | 638,311,247 | `a00f383f2734850cf61370dc687cb09e9b400648549567a2f6a43e5c6a99aaf2` |

## K3 & K8. Jumlah Baris Terbaca (Hitungan Sendiri)

- **`ethylene_CO.txt`**: `4,208,261` baris valid (durasi `0.00` s.d. `42087.55` s), `0` baris rusak.
- **`ethylene_methane.txt`**: `4,178,504` baris valid (durasi `0.00` s.d. `41790.19` s), `0` baris rusak.

> **K8 (Selisih Metadata Laman):** Laman UCI mencantumkan `4.178.504` baris (merujuk pada `ethylene_methane.txt`), sedangkan `ethylene_CO.txt` memiliki `4.208.261` baris.

## K4. Daftar Kolom & Peran
- **Kolom 1:** `Time (seconds)` — penanda waktu/pengelompokan blok waktu
- **Kolom 2:** `CO conc (ppm)` atau `Methane conc (ppm)` — **Target Regresi 1**
- **Kolom 3:** `Ethylene conc (ppm)` — **Target Regresi 2**
- **Kolom 4–19:** 16 pembacaan sensor (`S1..S16`, 4 tipe Figaro TGS × 4 unit) — **Masukan**
- **Konversi pra-pemrosesan:** `kOhm = 40000 / max(Si, 1.0)` (sesuai rumus UCI `kOhm = 40000 / Si`).

## K5 & K6. Sebaran Target, Nilai Ekstrem, & Catatan Si <= 0

### `ethylene_CO.txt`
- `CO (ppm)`: min `0.00`, max `533.33`
- `Ethylene (ppm)`: min `0.00`, max `20.00`
- Sebaran kondisi (baris): Clean `1,249,996`, CO saja `790,192`, Ethylene saja `1,201,509`, Campuran `966,564`.
- Baris dengan minimal 1 kanal `Si <= 0`: `834,550` (ditangani dengan clamping `max(Si, 1.0)` sebelum `40000 / Si` agar tidak terjadi pembagian nol/negatif).

### `ethylene_methane.txt`
- `Methane (ppm)`: min `0.00`, max `296.67`
- `Ethylene (ppm)`: min `0.00`, max `20.00`
- Sebaran kondisi (baris): Clean `1,374,390`, Methane saja `1,001,154`, Ethylene saja `954,362`, Campuran `848,598`.
- Baris dengan minimal 1 kanal `Si <= 0`: `162` (ditangani dengan clamping `max(Si, 1.0)` sebelum `40000 / Si` agar tidak terjadi pembagian nol/negatif).

## K7. Variabel Pengelompokan
- Kedua berkas adalah **dua kampanye pengukuran terpisah**, tidak dicampur dalam satu kolam acak.
- Di dalam tiap kampanye, data dibagi berdasarkan **blok waktu berurutan (`Time`)** dengan jeda minimal 1 panjang jendela penuh (`10 detik`) agar tidak ada kebocoran jendela antar lipatan.
