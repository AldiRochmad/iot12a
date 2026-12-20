"""
Serial Feeder untuk Tugas P3 (Regresi Konsentrasi Gas D3)
Mengirim cuplikan jendela waktu 10 detik (konversi kOhm = 40000/Si) ke ESP32-S3 lewat USB COM.

Contoh jalankan:
  python serial_feeder_regresi.py --port COM4 --kampanye co --samples 100
"""

import argparse
import os
import time
import serial

DATA_DIR = r"E:\IOT 12 A ETS\gas+sensor+array+under+dynamic+gas+mixtures"


def iter_test_windows(filename: str, max_windows: int):
    path = os.path.join(DATA_DIR, filename)
    start_offset = int(os.path.getsize(path) * 0.76)  # sisi uji akhir
    buf_s, buf_t = [], []
    sec_s, sec_t = [], []
    count = 0

    with open(path, "r", encoding="utf-8") as f:
        f.seek(start_offset)
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) != 19:
                continue
            vals = [float(x) for x in parts]
            kohm = [40000.0 / max(vals[3 + k], 1.0) for k in range(16)]
            buf_s.append(kohm)
            buf_t.append((vals[1], vals[2]))
            if len(buf_s) == 100:
                sec_s.append([sum(r[k] for r in buf_s) / 100.0 for k in range(16)])
                sec_t.append((sum(t[0] for t in buf_t) / 100.0, sum(t[1] for t in buf_t) / 100.0))
                buf_s.clear()
                buf_t.clear()
                if len(sec_s) == 10:
                    feat = [sum(r[k] for r in sec_s) / 10.0 for k in range(16)]
                    g1_true, eth_true = sec_t[-1]
                    yield g1_true, eth_true, feat
                    sec_s = sec_s[5:]
                    sec_t = sec_t[5:]
                    count += 1
                    if count >= max_windows:
                        return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, help="Port COM ESP32, misal COM4")
    p.add_argument("--kampanye", choices=["co", "methane"], default="co")
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--interval", type=float, default=0.3)
    args = p.parse_args()

    fname = "ethylene_CO.txt" if args.kampanye == "co" else "ethylene_methane.txt"
    cid = 0 if args.kampanye == "co" else 1
    gas1_label = "CO" if cid == 0 else "Methane"
    data = list(iter_test_windows(fname, args.samples))

    print(f"[FEEDER] Mengirim {len(data)} jendela uji ({fname}) ke {args.port}...")
    with serial.Serial(args.port, 115200, timeout=0.5) as ser:
        time.sleep(0.4)
        ser.reset_input_buffer()
        ser.write(f"START:P3_{args.kampanye}\n".encode())
        time.sleep(0.3)

        for i, (g1_t, eth_t, feat) in enumerate(data, start=1):
            f_str = ",".join(f"{v:.3f}" for v in feat)
            ser.write(f"SAMPLE,{cid},{g1_t:.2f},{eth_t:.2f},{f_str}\n".encode())
            ack = ser.readline().decode("utf-8", errors="replace").strip()
            print(f"[{i:03d}/{len(data)}] Asli: {gas1_label}={g1_t:6.1f} Eth={eth_t:5.2f} ppm | ESP32: {ack}")
            time.sleep(args.interval)

        ser.write(b"STOP\n")
        print("[SELESAI] Data terkirim dan run ditutup.")


if __name__ == "__main__":
    main()
