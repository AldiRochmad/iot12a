"""
Langkah 2: Pelatihan Regresi TinyML (Tugas P3 — Dataset D3)
Memenuhi seluruh ketentuan Panduan Penugasan IoT 5A-5C:
1. Pembacaan bertahap (chunked) + konversi resistansi kOhm = 40000 / max(Si, 1.0)
2. Pembentukan jendela waktu (window_sec=10s, step_sec=5s) -> fitur rata-rata 16 sensor
3. Kampanye dipisah (ethylene_CO.txt dan ethylene_methane.txt tidak dicampur)
4. Pembagian blok waktu dengan jeda (gap >= 1 panjang jendela penuh)
5. Garis dasar Ridge Regression vs TinyML MLP (16 -> 24 -> 12 -> 2)
6. Kuantisasi int8 simetris per lapis + verifikasi G3
7. Keluaran:
   - hasil/manifes_uji.json (+ SHA-256)
   - hasil/skor_per_lipatan.csv
   - hasil/metrik_ringkas.json
   - hasil/residu_prediksi.csv
   - hasil/vektor_acuan.csv
   - hasil/lingkungan.txt
   - firmware/src/model.rs (bobot int8 + 100 vektor uji acuan)
"""

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT_DIR, "python", "config.json"), "r", encoding="utf-8") as f:
    CFG = json.load(f)

DATA_DIR = CFG["dataset_dir"]
OUT_HASIL = os.path.join(ROOT_DIR, "hasil")
OUT_MODEL_RS = os.path.join(ROOT_DIR, "firmware", "src", "model.rs")
SEED = int(CFG["seed"])


def build_windows_chunked(filename: str):
    """Baca file 100 Hz secara bertahap -> konversi kOhm = 40000/Si -> 1 Hz -> jendela waktu."""
    path = os.path.join(DATA_DIR, filename)
    clamp_min = float(CFG["si_clamp_min"])
    hz = int(CFG["sampling_hz"])
    win_sec = int(CFG["window_sec"])
    step_sec = int(CFG["step_sec"])

    sec_sensors = []
    sec_targets = []
    sec_times = []
    buf_s = []
    buf_t = []
    buf_time = []

    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) != 19:
                continue
            vals = [float(x) for x in parts]
            # Konversi wajib UCI: kOhm = 40000 / Si (clamp agar tidak bagi nol/negatif)
            si = np.maximum(np.array(vals[3:], dtype=np.float64), clamp_min)
            kohm = 40000.0 / si
            buf_s.append(kohm)
            buf_t.append((vals[1], vals[2]))
            buf_time.append(vals[0])

            if len(buf_s) == hz:
                sec_sensors.append(np.mean(buf_s, axis=0))
                sec_targets.append(np.mean(buf_t, axis=0))
                sec_times.append((buf_time[0], buf_time[-1]))
                buf_s.clear()
                buf_t.clear()
                buf_time.clear()

    sec_sensors = np.array(sec_sensors, dtype=np.float32)
    sec_targets = np.array(sec_targets, dtype=np.float32)

    X_win, y_win, t_bounds = [], [], []
    n_sec = len(sec_sensors)
    for start in range(0, n_sec - win_sec + 1, step_sec):
        end = start + win_sec
        X_win.append(sec_sensors[start:end].mean(axis=0))
        y_win.append(sec_targets[end - 1])  # target di akhir jendela
        t_bounds.append((sec_times[start][0], sec_times[end - 1][1]))

    return np.array(X_win, dtype=np.float32), np.array(y_win, dtype=np.float32), t_bounds


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Hitung MAE, RMSE, Bias (rata-rata galat bertanda), dan R2 per kolom gas."""
    res = []
    for j in range(y_true.shape[1]):
        err = y_pred[:, j] - y_true[:, j]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true[:, j] - np.mean(y_true[:, j])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
        res.append({"mae": mae, "rmse": rmse, "bias": bias, "r2": r2})
    return res


def fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float):
    """Baseline wajib: Regresi Linier dengan regularisasi L2 (Ridge)."""
    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-6)
    Xn = (X_tr - mean) / std
    Xb = np.hstack([Xn, np.ones((len(Xn), 1), dtype=np.float32)])
    reg = np.eye(Xb.shape[1], dtype=np.float32) * alpha
    reg[-1, -1] = 0.0  # jangan regularisasi bias
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_tr)
    return mean, std, W


def predict_ridge(X: np.ndarray, mean, std, W):
    Xn = (X - mean) / std
    Xb = np.hstack([Xn, np.ones((len(Xn), 1), dtype=np.float32)])
    return np.maximum(Xb @ W, 0.0)


def relu(z):
    return np.maximum(0.0, z)


def train_mlp_reg(X_tr_raw, y_tr, X_val_raw=None, y_val=None, seed=SEED,
                  session="Training", gas1_name="Gas1"):
    rng = np.random.default_rng(seed)
    mean = X_tr_raw.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr_raw.std(axis=0), 1e-6).astype(np.float32)
    X_tr = (X_tr_raw - mean) / std

    n_in = X_tr.shape[1]
    h1 = int(CFG["mlp_hidden1"])
    h2 = int(CFG["mlp_hidden2"])
    n_out = y_tr.shape[1]
    epochs = int(CFG["mlp_epochs"])
    lr = float(CFG["mlp_lr"])

    # Skala target agar gradien stabil antara gas1 (ratusan ppm) dan etilena (0-20 ppm)
    y_scale = np.maximum(y_tr.std(axis=0), 1.0).astype(np.float32)
    y_tr_s = y_tr / y_scale

    # Validation menggunakan statistik dan skala target milik training.
    has_val = X_val_raw is not None and y_val is not None
    if has_val:
        X_val = (X_val_raw - mean) / std
        y_val_s = y_val / y_scale

    print(f"\n  [MLP] {session} | {gas1_name} + Ethylene | "
          f"Train={len(X_tr):,} | Val={len(X_val) if has_val else 0:,} | "
          f"Epochs={epochs}", flush=True)

    W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, h1)).astype(np.float32)
    b1 = np.zeros(h1, dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / h1), (h1, h2)).astype(np.float32)
    b2 = np.zeros(h2, dtype=np.float32)
    W3 = rng.normal(0, np.sqrt(2.0 / h2), (h2, n_out)).astype(np.float32)
    b3 = np.zeros(n_out, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    l2 = 1e-4
    bs = 128

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_tr))
        cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * ep / epochs))
        for start in range(0, len(X_tr), bs):
            idx = perm[start : start + bs]
            xb = X_tr[idx]
            yb = y_tr_s[idx]

            z1 = xb @ W1 + b1
            a1 = relu(z1)
            z2 = a1 @ W2 + b2
            a2 = relu(z2)
            pred = a2 @ W3 + b3

            diff = (pred - yb) * (2.0 / len(xb) / n_out)
            dW3 = a2.T @ diff + l2 * W3
            db3 = diff.sum(axis=0)
            da2 = diff @ W3.T
            dz2 = da2 * (z2 > 0)
            dW2 = a1.T @ dz2 + l2 * W2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0)
            dW1 = xb.T @ dz1 + l2 * W1
            db1 = dz1.sum(axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            step += 1
            for k in range(len(params)):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * (grads[k] ** 2)
                m_h = m[k] / (1 - 0.9 ** step)
                v_h = v[k] / (1 - 0.999 ** step)
                params[k] -= cur_lr * m_h / (np.sqrt(v_h) + 1e-8)

        # TRAINING MONITOR: evaluasi setelah semua batch dalam satu epoch.
        # Tidak memperbarui bobot atau menggunakan data test.
        train_pred = relu(relu(X_tr @ W1 + b1) @ W2 + b2) @ W3 + b3
        train_loss = float(np.mean((train_pred - y_tr_s) ** 2))
        pred_ppm = np.maximum(train_pred * y_scale, 0.0)
        mae = np.mean(np.abs(pred_ppm - y_tr), axis=0)
        rmse = np.sqrt(np.mean((pred_ppm - y_tr) ** 2, axis=0))

        log_line = (
            f"    Epoch {ep:03d}/{epochs} | Train Loss={train_loss:.6f} | "
            f"Train MAE {gas1_name}={mae[0]:.2f} ppm, Eth={mae[1]:.2f} ppm | "
            f"Train RMSE {gas1_name}={rmse[0]:.2f} ppm, Eth={rmse[1]:.2f} ppm"
        )

        # Selama cross-validation, tampilkan metrik validasi per epoch.
        if has_val:
            val_pred = relu(relu(X_val @ W1 + b1) @ W2 + b2) @ W3 + b3
            val_loss = float(np.mean((val_pred - y_val_s) ** 2))
            val_ppm = np.maximum(val_pred * y_scale, 0.0)
            val_mae = np.mean(np.abs(val_ppm - y_val), axis=0)
            val_rmse = np.sqrt(np.mean((val_ppm - y_val) ** 2, axis=0))
            log_line += (
                f" | Val Loss={val_loss:.6f} | "
                f"Val MAE {gas1_name}={val_mae[0]:.2f} ppm, Eth={val_mae[1]:.2f} ppm | "
                f"Val RMSE {gas1_name}={val_rmse[0]:.2f} ppm, Eth={val_rmse[1]:.2f} ppm"
            )

        print(f"{log_line} | LR={cur_lr:.6f}", flush=True)

    # Lipat y_scale ke W3 & b3 sehingga inferensi langsung keluar satuan ppm!
    W3_ppm = W3 * y_scale[None, :]
    b3_ppm = b3 * y_scale
    return mean, std, [W1, b1, W2, b2, W3_ppm, b3_ppm]


def predict_mlp_f32(X_raw, mean, std, params):
    W1, b1, W2, b2, W3, b3 = params
    X = (X_raw - mean) / std
    a1 = relu(X @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    return np.maximum(a2 @ W3 + b3, 0.0)


def quantize_weights_int8(params):
    """Kuantisasi int8 simetris per lapis untuk bobot W1, W2, W3; bias tetap f32."""
    W1, b1, W2, b2, W3, b3 = params
    q_info = {}
    for name, W in [("W1", W1), ("W2", W2), ("W3", W3)]:
        max_abs = float(np.max(np.abs(W)))
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        Wq = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        q_info[name] = (Wq, float(scale))
    return q_info, (b1, b2, b3)


def predict_mlp_int8_sim(X_raw, mean, std, q_info, biases):
    Wq1, s1 = q_info["W1"]
    Wq2, s2 = q_info["W2"]
    Wq3, s3 = q_info["W3"]
    b1, b2, b3 = biases

    W1_d = Wq1.astype(np.float32) * s1
    W2_d = Wq2.astype(np.float32) * s2
    W3_d = Wq3.astype(np.float32) * s3

    X = (X_raw - mean) / std
    a1 = relu(X @ W1_d + b1)
    a2 = relu(a1 @ W2_d + b2)
    return np.maximum(a2 @ W3_d + b3, 0.0)


def format_arr(arr, fmt="{:.6f}"):
    flat = arr.flatten()
    lines = []
    for i in range(0, len(flat), 8):
        lines.append(", ".join(fmt.format(v) for v in flat[i : i + 8]))
    return ",\n    ".join(lines)


def run_campaign(fname: str, gas1_name: str, model_prefix: str):
    print(f"\n=== KAMPANYE: {fname} ({gas1_name} & Ethylene) ===")
    X, y, t_bounds = build_windows_chunked(fname)
    n = len(X)
    gap = int(CFG["gap_windows"])
    n_folds = int(CFG["n_folds"])
    test_n = int(n * float(CFG["test_ratio"]))
    dev_n = n - test_n - gap

    X_dev, y_dev = X[:dev_n], y[:dev_n]
    X_test, y_test = X[dev_n + gap :], y[dev_n + gap :]
    t_test_start = t_bounds[dev_n + gap][0]
    t_test_end = t_bounds[-1][1]

    print(f"  Total jendela: {n:,} | Dev (CV): {len(X_dev):,} | Jeda: {gap} jendela | Uji Akhir: {len(X_test):,}")

    # Validasi silang blok waktu dengan jeda (di dalam Dev)
    fold_size = len(X_dev) // n_folds
    fold_rows = []
    for k in range(n_folds):
        vs = k * fold_size
        ve = (k + 1) * fold_size if k < n_folds - 1 else len(X_dev)
        # Bangun indeks latih dengan membuang jeda di kiri & kanan blok validasi
        tr_idx = [i for i in range(len(X_dev)) if (i < vs - gap) or (i >= ve + gap)]
        Xv, yv = X_dev[vs:ve], y_dev[vs:ve]
        Xtr, ytr = X_dev[tr_idx], y_dev[tr_idx]

        # Baseline Ridge
        r_m, r_s, r_W = fit_ridge(Xtr, ytr, float(CFG["ridge_alpha"]))
        yp_ridge = predict_ridge(Xv, r_m, r_s, r_W)
        m_ridge = calc_metrics(yv, yp_ridge)

        # TinyML MLP
        m_m, m_s, m_p = train_mlp_reg(
            Xtr, ytr, X_val_raw=Xv, y_val=yv, seed=SEED + k,
            session=f"Fold {k+1}/{n_folds}", gas1_name=gas1_name
        )
        yp_mlp = predict_mlp_f32(Xv, m_m, m_s, m_p)
        m_mlp = calc_metrics(yv, yp_mlp)

        for model_name, met in [("Ridge", m_ridge), ("MLP_f32", m_mlp)]:
            for gi, gname in enumerate([gas1_name, "Ethylene"]):
                fold_rows.append({
                    "kampanye": model_prefix,
                    "lipatan": k + 1,
                    "model": model_name,
                    "gas": gname,
                    **met[gi],
                })
        print(
            f"  Fold {k+1}/{n_folds} | Ridge MAE=({m_ridge[0]['mae']:.1f}, {m_ridge[1]['mae']:.2f}) "
            f"| MLP MAE=({m_mlp[0]['mae']:.1f}, {m_mlp[1]['mae']:.2f})"
        )

    # Latih final di seluruh Dev, uji di Holdout Test
    r_m, r_s, r_W = fit_ridge(X_dev, y_dev, float(CFG["ridge_alpha"]))
    yp_ridge_test = predict_ridge(X_test, r_m, r_s, r_W)
    met_ridge_test = calc_metrics(y_test, yp_ridge_test)

    mean, std, params = train_mlp_reg(
        X_dev, y_dev, seed=SEED,
        session="Final training (seluruh development set)", gas1_name=gas1_name
    )
    yp_f32_test = predict_mlp_f32(X_test, mean, std, params)
    met_f32_test = calc_metrics(y_test, yp_f32_test)

    q_info, biases = quantize_weights_int8(params)
    yp_int8_test = predict_mlp_int8_sim(X_test, mean, std, q_info, biases)
    met_int8_test = calc_metrics(y_test, yp_int8_test)

    max_q_diff = float(np.max(np.abs(yp_f32_test - yp_int8_test)))
    weight_bytes = sum(q[0].size for q in q_info.values()) + sum(b.size * 4 for b in biases) + (mean.size + std.size) * 4

    print(f"  [TEST] Ridge   MAE: {gas1_name}={met_ridge_test[0]['mae']:.2f} ppm (R2={met_ridge_test[0]['r2']:.3f}) | Eth={met_ridge_test[1]['mae']:.2f} ppm (R2={met_ridge_test[1]['r2']:.3f})")
    print(f"  [TEST] MLP f32 MAE: {gas1_name}={met_f32_test[0]['mae']:.2f} ppm (R2={met_f32_test[0]['r2']:.3f}) | Eth={met_f32_test[1]['mae']:.2f} ppm (R2={met_f32_test[1]['r2']:.3f})")
    print(f"  [TEST] MLP i8  MAE: {gas1_name}={met_int8_test[0]['mae']:.2f} ppm | Eth={met_int8_test[1]['mae']:.2f} ppm | Selisih maks f32-vs-i8={max_q_diff:.3f} ppm | Bobot={weight_bytes} B")

    return {
        "kampanye": model_prefix,
        "filename": fname,
        "gas1_name": gas1_name,
        "n_windows_total": n,
        "n_dev": len(X_dev),
        "n_test": len(X_test),
        "t_test_range": [float(t_test_start), float(t_test_end)],
        "fold_rows": fold_rows,
        "ridge_test": met_ridge_test,
        "mlp_f32_test": met_f32_test,
        "mlp_int8_test": met_int8_test,
        "max_q_diff": max_q_diff,
        "weight_bytes": weight_bytes,
        "mean": mean,
        "std": std,
        "q_info": q_info,
        "biases": biases,
        "X_test": X_test,
        "y_test": y_test,
        "yp_int8_test": yp_int8_test,
    }


def export_rust_model(co_res, me_res):
    """Bangkitkan firmware/src/model.rs berisi bobot int8 kedua kampanye + 100 vektor acuan."""
    rng = np.random.default_rng(SEED)
    # 50 vektor acuan dari CO (termasuk kasus min, max, acak) + 50 dari Methane
    refs = []
    for cid, res in [(0, co_res), (1, me_res)]:
        X_t, y_t, yp = res["X_test"], res["y_test"], res["yp_int8_test"]
        idxs = {0, int(np.argmax(y_t[:, 0])), int(np.argmax(y_t[:, 1])), int(np.argmin(y_t[:, 0]))}
        avail = [i for i in range(len(X_t)) if i not in idxs]
        chosen = rng.choice(avail, size=50 - len(idxs), replace=False).tolist()
        for i in list(idxs) + chosen:
            refs.append((cid, X_t[i], y_t[i], yp[i]))

    # Simpan juga ke hasil/vektor_acuan.csv
    with open(os.path.join(OUT_HASIL, "vektor_acuan.csv"), "w", encoding="utf-8") as f:
        f.write("kampanye_id,target_gas1_ppm,target_eth_ppm,py_int8_gas1_ppm,py_int8_eth_ppm," + ",".join(f"ch{k+1:02d}_kohm" for k in range(16)) + "\n")
        for cid, xv, yv, pv in refs:
            xs = ",".join(f"{v:.4f}" for v in xv)
            f.write(f"{cid},{yv[0]:.4f},{yv[1]:.4f},{pv[0]:.4f},{pv[1]:.4f},{xs}\n")

    h1, h2 = int(CFG["mlp_hidden1"]), int(CFG["mlp_hidden2"])
    with open(OUT_MODEL_RS, "w", encoding="utf-8") as f:
        f.write("// DIBANGKITKAN OLEH python/02_latih_regresi_dan_ekspor.py -- JANGAN DIEDIT MANUAL.\n")
        f.write(f"// seed: {SEED} | skema: int8 simetris per lapis\n\n")
        f.write("pub const NUM_FEATURES: usize = 16;\n")
        f.write(f"pub const H1: usize = {h1};\n")
        f.write(f"pub const H2: usize = {h2};\n")
        f.write("pub const NUM_OUTPUTS: usize = 2;\n\n")
        f.write("pub struct RegModel {\n")
        f.write("    pub mean: &'static [f32; NUM_FEATURES],\n")
        f.write("    pub std: &'static [f32; NUM_FEATURES],\n")
        f.write("    pub w1_q: &'static [i8; NUM_FEATURES * H1],\n")
        f.write("    pub w1_s: f32,\n")
        f.write("    pub b1: &'static [f32; H1],\n")
        f.write("    pub w2_q: &'static [i8; H1 * H2],\n")
        f.write("    pub w2_s: f32,\n")
        f.write("    pub b2: &'static [f32; H2],\n")
        f.write("    pub w3_q: &'static [i8; H2 * NUM_OUTPUTS],\n")
        f.write("    pub w3_s: f32,\n")
        f.write("    pub b3: &'static [f32; NUM_OUTPUTS],\n")
        f.write("}\n\n")

        for prefix, res in [("CO", co_res), ("ME", me_res)]:
            f.write(f"const {prefix}_MEAN: [f32; NUM_FEATURES] = [\n    {format_arr(res['mean'])}\n];\n")
            f.write(f"const {prefix}_STD: [f32; NUM_FEATURES] = [\n    {format_arr(res['std'])}\n];\n")
            for idx_w, wname in enumerate(["W1", "W2", "W3"], start=1):
                wq, sc = res["q_info"][wname]
                f.write(f"const {prefix}_{wname}_Q: [i8; {wq.size}] = [\n    {format_arr(wq, '{:d}')}\n];\n")
                f.write(f"const {prefix}_{wname}_S: f32 = {sc:.8e};\n")
            for idx_b, b in enumerate(res["biases"], start=1):
                f.write(f"const {prefix}_B{idx_b}: [f32; {b.size}] = [\n    {format_arr(b)}\n];\n")

            f.write(f"pub static MODEL_{prefix}: RegModel = RegModel {{\n")
            f.write(f"    mean: &{prefix}_MEAN, std: &{prefix}_STD,\n")
            f.write(f"    w1_q: &{prefix}_W1_Q, w1_s: {prefix}_W1_S, b1: &{prefix}_B1,\n")
            f.write(f"    w2_q: &{prefix}_W2_Q, w2_s: {prefix}_W2_S, b2: &{prefix}_B2,\n")
            f.write(f"    w3_q: &{prefix}_W3_Q, w3_s: {prefix}_W3_S, b3: &{prefix}_B3,\n")
            f.write("};\n\n")

        f.write(f"pub const REF_COUNT: usize = {len(refs)};\n")
        f.write(f"pub const REF_KAMPANYE: [u8; REF_COUNT] = [\n    {', '.join(str(r[0]) for r in refs)}\n];\n")
        f.write(f"pub const REF_X: [[f32; NUM_FEATURES]; REF_COUNT] = [\n")
        for _, xv, _, _ in refs:
            f.write("    [" + ", ".join(f"{v:.4f}" for v in xv) + "],\n")
        f.write("];\n")
        f.write(f"pub const REF_Y_TRUE: [[f32; 2]; REF_COUNT] = [\n")
        for _, _, yv, _ in refs:
            f.write(f"    [{yv[0]:.4f}, {yv[1]:.4f}],\n")
        f.write("];\n")
        f.write(f"pub const REF_Y_PY: [[f32; 2]; REF_COUNT] = [\n")
        for _, _, _, pv in refs:
            f.write(f"    [{pv[0]:.4f}, {pv[1]:.4f}],\n")
        f.write("];\n")


def main():
    co_res = run_campaign("ethylene_CO.txt", "CO", "CO_kampanye")
    me_res = run_campaign("ethylene_methane.txt", "Methane", "Methane_kampanye")

    # Simpan skor_per_lipatan.csv
    with open(os.path.join(OUT_HASIL, "skor_per_lipatan.csv"), "w", encoding="utf-8") as f:
        f.write("kampanye,lipatan,model,gas,mae,rmse,bias,r2\n")
        for r in co_res["fold_rows"] + me_res["fold_rows"]:
            f.write(f"{r['kampanye']},{r['lipatan']},{r['model']},{r['gas']},{r['mae']:.4f},{r['rmse']:.4f},{r['bias']:.4f},{r['r2']:.4f}\n")

    # Simpan residu_prediksi.csv (untuk gnuplot scatter & residu)
    with open(os.path.join(OUT_HASIL, "residu_prediksi.csv"), "w", encoding="utf-8") as f:
        f.write("kampanye,gas1_asli,gas1_pred,eth_asli,eth_pred\n")
        for res in [co_res, me_res]:
            for i in range(0, len(res["y_test"]), 5):
                yt, yp = res["y_test"][i], res["yp_int8_test"][i]
                f.write(f"{res['kampanye']},{yt[0]:.3f},{yp[0]:.3f},{yt[1]:.3f},{yp[1]:.3f}\n")

    # Simpan manifes_uji.json (dibekukan)
    manifes = {
        "schema_version": "1.0",
        "dataset": "D3",
        "dataset_doi": "10.24432/C5WP4C",
        "protokol": "blok-waktu-dengan-jeda-per-kampanye",
        "window_sec": CFG["window_sec"],
        "step_sec": CFG["step_sec"],
        "gap_windows": CFG["gap_windows"],
        "seed": SEED,
        "dibekukan_pada": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kampanye": {
            r["kampanye"]: {
                "n_windows_total": r["n_windows_total"],
                "n_dev": r["n_dev"],
                "n_test": r["n_test"],
                "rentang_waktu_uji_s": r["t_test_range"],
            }
            for r in [co_res, me_res]
        },
    }
    manifes_path = os.path.join(OUT_HASIL, "manifes_uji.json")
    with open(manifes_path, "w", encoding="utf-8") as f:
        json.dump(manifes, f, indent=2)

    # Simpan metrik_ringkas.json
    ringkas = {
        "seed": SEED,
        "anggaran_memori": CFG["anggaran_memori"],
        "total_bobot_kedua_model_byte": int(co_res["weight_bytes"] + me_res["weight_bytes"]),
        "kampanye": {
            r["kampanye"]: {
                "gas1": r["gas1_name"],
                "ridge_test": r["ridge_test"],
                "mlp_f32_test": r["mlp_f32_test"],
                "mlp_int8_test": r["mlp_int8_test"],
                "selisih_maks_kuantisasi_ppm": r["max_q_diff"],
                "bobot_byte": r["weight_bytes"],
            }
            for r in [co_res, me_res]
        },
    }
    with open(os.path.join(OUT_HASIL, "metrik_ringkas.json"), "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2)

    # Simpan lingkungan.txt
    with open(os.path.join(OUT_HASIL, "lingkungan.txt"), "w", encoding="utf-8") as f:
        f.write(f"Python: {sys.version}\nPlatform: {platform.platform()}\nnumpy: {np.__version__}\n")

    export_rust_model(co_res, me_res)
    rs_sha = hashlib.sha256(open(OUT_MODEL_RS, "rb").read()).hexdigest()
    print(f"\nSelesai! Semua hasil tersimpan di {OUT_HASIL}")
    print(f"Model Rust: {OUT_MODEL_RS} (SHA-256: {rs_sha[:16]}...)")


if __name__ == "__main__":
    main()
