"""
Langkah 1 (Milestone M1):
1. Hitung hash SHA-256 setiap file dataset D3 -> data/checksums.sha256
2. Baca file secara bertahap (chunked) agar RAM tetap hemat
3. Cek jumlah baris, nilai min/max, baris rusak, dan nilai Si <= 0
4. Buat otomatis data/kartu_data_D3.md
"""

import hashlib
import json
import os
from datetime import datetime, timezone

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT_DIR, "python", "config.json"), "r", encoding="utf-8") as f:
    CFG = json.load(f)

DATA_DIR = CFG["dataset_dir"]
OUT_SHA = os.path.join(ROOT_DIR, "data", "checksums.sha256")
OUT_CARD = os.path.join(ROOT_DIR, "data", "kartu_data_D3.md")

FILES = [
    ("ethylene_CO.txt", "CO", "Ethylene"),
    ("ethylene_methane.txt", "Methane", "Ethylene"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_file(filename: str, g1_name: str, g2_name: str) -> dict:
    path = os.path.join(DATA_DIR, filename)
    size_bytes = os.path.getsize(path)
    digest = sha256_file(path)

    total_rows = 0
    bad_rows = 0
    non_pos_si_rows = 0
    t_min, t_max = float("inf"), float("-inf")
    g1_min, g1_max = float("inf"), float("-inf")
    g2_min, g2_max = float("inf"), float("-inf")
    s_min = [float("inf")] * 16
    s_max = [float("-inf")] * 16
    c_clean = c_g1 = c_g2 = c_mix = 0

    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip()
        for line in f:
            parts = line.split()
            if len(parts) != 19:
                bad_rows += 1
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                bad_rows += 1
                continue

            total_rows += 1
            t, g1, g2 = vals[0], vals[1], vals[2]
            if t < t_min: t_min = t
            if t > t_max: t_max = t
            if g1 < g1_min: g1_min = g1
            if g1 > g1_max: g1_max = g1
            if g2 < g2_min: g2_min = g2
            if g2 > g2_max: g2_max = g2

            if g1 == 0 and g2 == 0:
                c_clean += 1
            elif g1 > 0 and g2 == 0:
                c_g1 += 1
            elif g1 == 0 and g2 > 0:
                c_g2 += 1
            else:
                c_mix += 1

            has_non_pos = False
            for k in range(16):
                sv = vals[3 + k]
                if sv <= 0.0:
                    has_non_pos = True
                if sv < s_min[k]: s_min[k] = sv
                if sv > s_max[k]: s_max[k] = sv
            if has_non_pos:
                non_pos_si_rows += 1

    return {
        "filename": filename,
        "size_bytes": size_bytes,
        "sha256": digest,
        "header": header,
        "total_rows": total_rows,
        "bad_rows": bad_rows,
        "non_pos_si_rows": non_pos_si_rows,
        "t_min": t_min,
        "t_max": t_max,
        "g1_name": g1_name,
        "g1_min": g1_min,
        "g1_max": g1_max,
        "g2_name": g2_name,
        "g2_min": g2_min,
        "g2_max": g2_max,
        "s_min": s_min,
        "s_max": s_max,
        "c_clean": c_clean,
        "c_g1": c_g1,
        "c_g2": c_g2,
        "c_mix": c_mix,
    }


def main():
    print("Menghitung SHA-256 dan memeriksa baris D3 (chunked)...")
    results = []
    for fname, g1, g2 in FILES:
        print(f"  Memproses {fname}...")
        res = inspect_file(fname, g1, g2)
        results.append(res)
        print(f"    -> {res['total_rows']:,} baris valid | {res['bad_rows']} rusak | {res['non_pos_si_rows']:,} baris punya Si <= 0")

    with open(OUT_SHA, "w", encoding="utf-8") as f:
        for r in results:
            f.write(f"{r['sha256']}  {r['filename']}\n")

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(OUT_CARD, "w", encoding="utf-8") as f:
        f.write("# Kartu Data D3 — Gas Sensor Array Under Dynamic Gas Mixtures\n\n")
        f.write("## K1. Identitas Himpunan Data\n")
        f.write("- **Nama Resmi:** Gas Sensor Array Under Dynamic Gas Mixtures\n")
        f.write("- **Tautan:** https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures\n")
        f.write("- **DOI:** 10.24432/C5WP4C\n")
        f.write("- **Lisensi:** CC BY 4.0 (Donatur: Jordi Fonollosa)\n")
        f.write(f"- **Tanggal Verifikasi:** {now_str}\n\n")

        f.write("## K2. Berkas, Ukuran, dan SHA-256\n\n")
        f.write("| Berkas | Ukuran (byte) | SHA-256 |\n|---|---:|---|\n")
        for r in results:
            f.write(f"| `{r['filename']}` | {r['size_bytes']:,} | `{r['sha256']}` |\n")

        f.write("\n## K3 & K8. Jumlah Baris Terbaca (Hitungan Sendiri)\n\n")
        for r in results:
            f.write(
                f"- **`{r['filename']}`**: `{r['total_rows']:,}` baris valid "
                f"(durasi `{r['t_min']:.2f}` s.d. `{r['t_max']:.2f}` s), `{r['bad_rows']}` baris rusak.\n"
            )
        f.write(
            "\n> **K8 (Selisih Metadata Laman):** Laman UCI mencantumkan `4.178.504` baris "
            "(merujuk pada `ethylene_methane.txt`), sedangkan `ethylene_CO.txt` memiliki `4.208.261` baris.\n\n"
        )

        f.write("## K4. Daftar Kolom & Peran\n")
        f.write("- **Kolom 1:** `Time (seconds)` — penanda waktu/pengelompokan blok waktu\n")
        f.write("- **Kolom 2:** `CO conc (ppm)` atau `Methane conc (ppm)` — **Target Regresi 1**\n")
        f.write("- **Kolom 3:** `Ethylene conc (ppm)` — **Target Regresi 2**\n")
        f.write("- **Kolom 4–19:** 16 pembacaan sensor (`S1..S16`, 4 tipe Figaro TGS × 4 unit) — **Masukan**\n")
        f.write("- **Konversi pra-pemrosesan:** `kOhm = 40000 / max(Si, 1.0)` (sesuai rumus UCI `kOhm = 40000 / Si`).\n\n")

        f.write("## K5 & K6. Sebaran Target, Nilai Ekstrem, & Catatan Si <= 0\n\n")
        for r in results:
            f.write(f"### `{r['filename']}`\n")
            f.write(f"- `{r['g1_name']} (ppm)`: min `{r['g1_min']:.2f}`, max `{r['g1_max']:.2f}`\n")
            f.write(f"- `{r['g2_name']} (ppm)`: min `{r['g2_min']:.2f}`, max `{r['g2_max']:.2f}`\n")
            f.write(
                f"- Sebaran kondisi (baris): Clean `{r['c_clean']:,}`, {r['g1_name']} saja `{r['c_g1']:,}`, "
                f"Ethylene saja `{r['c_g2']:,}`, Campuran `{r['c_mix']:,}`.\n"
            )
            f.write(
                f"- Baris dengan minimal 1 kanal `Si <= 0`: `{r['non_pos_si_rows']:,}` "
                f"(ditangani dengan clamping `max(Si, 1.0)` sebelum `40000 / Si` agar tidak terjadi pembagian nol/negatif).\n\n"
            )

        f.write("## K7. Variabel Pengelompokan\n")
        f.write("- Kedua berkas adalah **dua kampanye pengukuran terpisah**, tidak dicampur dalam satu kolam acak.\n")
        f.write("- Di dalam tiap kampanye, data dibagi berdasarkan **blok waktu berurutan (`Time`)** dengan jeda minimal 1 panjang jendela penuh (`10 detik`) agar tidak ada kebocoran jendela antar lipatan.\n")

    print(f"Selesai! Tersimpan:\n  - {OUT_SHA}\n  - {OUT_CARD}")


if __name__ == "__main__":
    main()
