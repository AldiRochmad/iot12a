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


def wait_until_ready(ser: serial.Serial, timeout_sec: float = 65.0) -> bool:
    """Tunggu sampai ESP32 selesai boot/Wi-Fi/100-vektor dan mencetak READY."""
    print(f"[WAIT] Menunggu ESP32 siap menerima Serial Feeder (maks {int(timeout_sec)}s)...", flush=True)
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        raw = ser.readline()
        if not raw:
            continue
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        if "READY:" in text or "ACK," in text:
            print(f"[ESP32] {text}", flush=True)
            return True
        if "Wi-Fi OK" in text or "UJI ACUAN" in text or "BENCHMARK" in text or "esp_netif" in text:
            print(f"[BOOT] {text}", flush=True)
    return False


def wait_ack(ser: serial.Serial, timeout_sec: float = 3.0) -> str:
    """Baca baris serial sampai menemukan ACK,... (abaikan baris log INFO/I)."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        raw = ser.readline()
        if not raw:
            continue
        text = raw.decode("utf-8", errors="replace").strip()
        if text.startswith("ACK,"):
            return text
    return "(no ACK)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, help="Port COM ESP32, misal COM15")
    p.add_argument("--kampanye", choices=["co", "methane"], default="co")
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--interval", type=float, default=0.3)
    p.add_argument("--no-wait", action="store_true", help="Langsung kirim tanpa menunggu READY")
    args = p.parse_args()

    fname = "ethylene_CO.txt" if args.kampanye == "co" else "ethylene_methane.txt"
    cid = 0 if args.kampanye == "co" else 1
    gas1_label = "CO" if cid == 0 else "Methane"
    data = list(iter_test_windows(fname, args.samples))

    print(f"[FEEDER] Membuka {args.port} untuk mengirim {len(data)} jendela uji ({fname})...", flush=True)
    with serial.Serial(
        args.port,
        115200,
        timeout=0.5,
        write_timeout=1.0,
        dsrdtr=False,
        rtscts=False,
    ) as ser:
        ser.dtr = False
        ser.rts = False
        if not args.no_wait:
            # Cek cepat dengan PING siapa tahu ESP32 sudah standby dan tidak reset
            ser.write(b"START:Check\n")
            ser.flush()
            ack0 = wait_ack(ser, timeout_sec=1.5)
            if ack0.startswith("ACK,"):
                ser.write(b"STOP\n")
                ser.flush()
                wait_ack(ser, timeout_sec=1.5)
            else:
                wait_until_ready(ser, timeout_sec=70.0)

        ser.reset_input_buffer()
        ser.write(f"START:P3_{args.kampanye}\n".encode())
        ser.flush()
        print(f"[START] {wait_ack(ser, timeout_sec=3.0)}", flush=True)
        time.sleep(0.2)

        for i, (g1_t, eth_t, feat) in enumerate(data, start=1):
            f_str = ",".join(f"{v:.3f}" for v in feat)
            try:
                ser.write(f"SAMPLE,{cid},{g1_t:.2f},{eth_t:.2f},{f_str}\n".encode())
                ser.flush()
            except serial.SerialTimeoutException:
                print(f"[{i:03d}/{len(data)}] [ERR] Write timeout ke {args.port}", flush=True)
                continue
            ack = wait_ack(ser, timeout_sec=3.0)
            print(f"[{i:03d}/{len(data)}] Asli: {gas1_label}={g1_t:6.1f} Eth={eth_t:5.2f} ppm | ESP32: {ack}", flush=True)
            time.sleep(args.interval)

        try:
            ser.write(b"STOP\n")
            ser.flush()
            print(f"[STOP] {wait_ack(ser, timeout_sec=3.0)}", flush=True)
        except serial.SerialTimeoutException:
            pass
        print("[SELESAI] Data terkirim dan run ditutup.", flush=True)


if __name__ == "__main__":
    main()
