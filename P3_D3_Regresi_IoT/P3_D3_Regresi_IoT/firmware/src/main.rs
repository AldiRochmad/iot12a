//! Tugas P3 (Dataset D3) — Firmware Regresi TinyML int8 ESP32-S3 (Jalur B: std ESP-IDF)
//!
//! Fitur sesuai Panduan Penugasan IoT 5A-5C:
//!   1. Modul inferensi terpisah (src/inferensi.rs & src/model.rs)
//!   2. Uji mandiri 100 vektor acuan Python vs papan saat boot
//!   3. Benchmark waktu inferensi 1000x (median, p95, max dalam mikrodetik)
//!   4. Mode Replay via Serial Feeder (START / SAMPLE,<kampanye_id>,<g1_true>,<eth_true>,<16_kohm> / STOP)
//!      atau Auto-Replay 100 vektor uji jika tidak ada input serial.

mod inferensi;
mod model;

use anyhow::Result;
use firmware_app_api::{
    tinyml::{self, Complete, Inference, Memory, Model, Snapshot, Timing},
    AppContext,
};
use inferensi::inferensi_int8;
use model::{
    MODEL_CO, MODEL_ME, NUM_FEATURES, REF_COUNT, REF_KAMPANYE, REF_X, REF_Y_PY, REF_Y_TRUE,
};
use serde_json::json;
use std::{
    ffi::c_void,
    ptr,
    thread,
    time::{Duration, Instant},
};

extern "C" {
    fn uart_is_driver_installed(uart_num: i32) -> bool;
    fn uart_driver_install(
        uart_num: i32,
        rx_buffer_size: i32,
        tx_buffer_size: i32,
        queue_size: i32,
        uart_queue: *mut c_void,
        intr_alloc_flags: i32,
    ) -> i32;
    fn uart_read_bytes(uart_num: i32, buf: *mut u8, length: u32, ticks_to_wait: u32) -> i32;
}

fn init_uart0_rx() {
    unsafe {
        if !uart_is_driver_installed(0) {
            let err = uart_driver_install(0, 2048, 0, 0, ptr::null_mut(), 0);
            if err == 0 {
                log::info!("[UART0] Driver RX berhasil diaktifkan (2048 B buffer)");
            } else {
                log::warn!("[UART0] uart_driver_install gagal: err={}", err);
            }
        }
    }
}

fn uji_100_vektor_acuan() -> (f32, f32) {
    let mut selisih_maks = 0.0f32;
    let mut selisih_sum = 0.0f32;

    for i in 0..REF_COUNT {
        let m = if REF_KAMPANYE[i] == 0 { &MODEL_CO } else { &MODEL_ME };
        let pred = inferensi_int8(m, &REF_X[i]);
        let py = REF_Y_PY[i];
        let d0 = (pred[0] - py[0]).abs();
        let d1 = (pred[1] - py[1]).abs();
        let d = if d0 > d1 { d0 } else { d1 };
        if d > selisih_maks {
            selisih_maks = d;
        }
        selisih_sum += (d0 + d1) * 0.5;
    }
    let rata = selisih_sum / (REF_COUNT as f32);
    log::info!(
        "[UJI ACUAN 100 VEKTOR] selisih_maks={:.6} ppm | selisih_rata={:.6} ppm",
        selisih_maks, rata
    );
    (selisih_maks, rata)
}

fn benchmark_1000x() -> (f64, f64, f64) {
    let mut times_us = Vec::with_capacity(1000);
    // Warm-up cache
    let _ = inferensi_int8(&MODEL_CO, &REF_X[0]);

    for i in 0..1000 {
        let x = &REF_X[i % REF_COUNT];
        let t0 = Instant::now();
        let out = inferensi_int8(&MODEL_CO, x);
        std::hint::black_box(out);
        times_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    times_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times_us[500];
    let p95 = times_us[950];
    let max_t = times_us[999];
    log::info!(
        "[BENCHMARK 1000x] median={:.2}us | p95={:.2}us | max={:.2}us",
        median, p95, max_t
    );
    (median, p95, max_t)
}

fn read_serial_line(buf: &mut Vec<u8>) -> Option<String> {
    let mut byte = [0u8; 1];
    loop {
        let n = unsafe { uart_read_bytes(0, byte.as_mut_ptr(), 1, 2) };
        if n > 0 {
            let b = byte[0];
            if b == b'\n' {
                let line = String::from_utf8_lossy(buf).trim().to_string();
                buf.clear();
                if !line.is_empty() {
                    return Some(line);
                }
            } else if b != b'\r' && buf.len() < 512 {
                buf.push(b);
            }
        } else {
            if !buf.is_empty() {
                continue;
            }
            return None;
        }
    }
}

/// Format: SAMPLE,<kampanye_id:0|1>,<gas1_true_ppm>,<eth_true_ppm>,<16 float kOhm>
fn parse_sample(line: &str) -> Option<(u8, f32, f32, [f32; NUM_FEATURES])> {
    let rest = line.strip_prefix("SAMPLE,")?;
    let parts: Vec<&str> = rest.split(',').collect();
    if parts.len() != 3 + NUM_FEATURES {
        return None;
    }
    let cid = parts[0].trim().parse::<u8>().ok()?;
    let g1_true = parts[1].trim().parse::<f32>().ok()?;
    let eth_true = parts[2].trim().parse::<f32>().ok()?;
    let mut x = [0.0f32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {
        x[i] = parts[3 + i].trim().parse::<f32>().ok()?;
    }
    Some((cid, g1_true, eth_true, x))
}

fn publish_reg_sample(
    telemetry: &mut tinyml::Telemetry,
    sample_id: &str,
    cid: u8,
    g1_true: f32,
    eth_true: f32,
    x: &[f32; NUM_FEATURES],
    pred: [f32; 2],
    inf_us: f64,
) {
    let kampanye_name = if cid == 0 { "ethylene_CO" } else { "ethylene_methane" };
    let gas1_name = if cid == 0 { "CO" } else { "Methane" };

    // Kategorisasi ringan hanya untuk field ringkasan dashboard
    let label_true = if eth_true > 0.0 { "Ethylene+Mix" } else if g1_true > 0.0 { gas1_name } else { "Clean" };
    let label_pred = if pred[1] > 2.0 { "Ethylene+Mix" } else if pred[0] > 20.0 { gas1_name } else { "Clean" };

    let sys = tinyml::system_metrics();
    let result = Inference {
        sample_id: json!(sample_id),
        actual_class: Some(label_true.to_string()),
        predicted_class: Some(label_pred.to_string()),
        confidence: Some(1.0),
        timing: Some(Timing {
            inference_us: Some(inf_us),
            ..Default::default()
        }),
        system: Some(sys),
        ..Default::default()
    };

    let other = json!({
        "mode": "replay",
        "synthetic": false,
        "kampanye": kampanye_name,
        "gas1_name": gas1_name,
        "actual_gas1_ppm": g1_true,
        "pred_gas1_ppm": pred[0],
        "err_gas1_ppm": (pred[0] - g1_true).abs(),
        "actual_eth_ppm": eth_true,
        "pred_eth_ppm": pred[1],
        "err_eth_ppm": (pred[1] - eth_true).abs(),
        "ch01_kohm": x[0], "ch02_kohm": x[1], "ch03_kohm": x[2], "ch04_kohm": x[3],
        "ch05_kohm": x[4], "ch06_kohm": x[5], "ch07_kohm": x[6], "ch08_kohm": x[7],
        "ch09_kohm": x[8], "ch10_kohm": x[9], "ch11_kohm": x[10], "ch12_kohm": x[11],
        "ch13_kohm": x[12], "ch14_kohm": x[13], "ch15_kohm": x[14], "ch16_kohm": x[15],
    });
    let _ = telemetry.publish_result(result, other);
}

pub fn setup(_context: &mut AppContext) -> Result<(f32, f64)> {
    log::info!("==============================================================");
    log::info!(" Tugas P3 (D3) — TinyML Regresi int8 (16->24->12->2)          ");
    log::info!(" Jalur Rust: std di atas ESP-IDF (OTA Managed App)            ");
    log::info!("==============================================================");
    let (selisih_maks, _) = uji_100_vektor_acuan();
    let (_med, p95, _max_t) = benchmark_1000x();
    Ok((selisih_maks, p95))
}

pub fn main(context: AppContext, (selisih_maks, p95_us): (f32, f64)) -> Result<()> {
    while !context.network.is_connected() {
        thread::sleep(Duration::from_millis(300));
    }
    log::info!("Wi-Fi OK — Menunggu registrasi OTA dashboard (~30s)...");
    thread::sleep(Duration::from_secs(30));

    // Jalankan 1 siklus replay otomatis 100 vektor acuan agar dashboard langsung terisi,
    // lalu standby menerima perintah Serial Feeder (START / SAMPLE,... / STOP).
    let run_id = tinyml::Telemetry::new_run_id();
    if let Ok(mut tele) = tinyml::Telemetry::new(&context.device.device_id, &run_id) {
        let _ = tele.start_run(
            tinyml::Start {
                run_name: Some("P3 D3 Uji Acuan 100 Vektor".into()),
                mode: Some("replay".into()),
                model: Some(Model {
                    name: Some("p3-d3-mlp-int8".into()),
                    version: Some("1.0".into()),
                    model_format: Some("rust-int8-mlp".into()),
                    quantization: Some("int8".into()),
                    model_size_bytes: Some(1952),
                    ..Default::default()
                }),
                ..Default::default()
            },
            json!({
                "mode": "replay",
                "synthetic": false,
                "selisih_maks_python_vs_papan_ppm": selisih_maks,
                "waktu_inferensi_p95_us": p95_us,
            }),
        );

        for i in 0..REF_COUNT {
            let cid = REF_KAMPANYE[i];
            let m = if cid == 0 { &MODEL_CO } else { &MODEL_ME };
            let t0 = Instant::now();
            let pred = inferensi_int8(m, &REF_X[i]);
            let inf_us = (t0.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
            publish_reg_sample(
                &mut tele,
                &format!("ref-{:03}", i + 1),
                cid,
                REF_Y_TRUE[i][0],
                REF_Y_TRUE[i][1],
                &REF_X[i],
                pred,
                inf_us,
            );
            thread::sleep(Duration::from_millis(150));
        }

        let sys = tinyml::system_metrics();
        let _ = tele.publish_metrics(
            Snapshot {
                samples_processed: Some(REF_COUNT as u64),
                memory: Some(Memory {
                    free_heap_bytes: sys.free_heap_bytes,
                    minimum_free_heap_bytes: sys.minimum_free_heap_bytes,
                    ..Default::default()
                }),
                ..Default::default()
            },
            json!({"p95_us": p95_us, "selisih_maks_ppm": selisih_maks}),
        );
        let _ = tele.complete_run(
            Complete {
                status: Some("completed".into()),
                samples_processed: Some(REF_COUNT as u64),
                ..Default::default()
            },
            json!({"selisih_maks_ppm": selisih_maks, "p95_us": p95_us}),
        );
    }

    init_uart0_rx();
    println!("READY: Serial Feeder Regresi P3 (START / SAMPLE,cid,g1,eth,16kohm / STOP)");
    let mut buf: Vec<u8> = Vec::with_capacity(512);
    let mut active_tele: Option<tinyml::Telemetry> = None;
    let mut seq = 0u64;

    loop {
        let Some(line) = read_serial_line(&mut buf) else {
            continue;
        };
        if line == "START" || line.starts_with("START:") {
            if let Some(mut prev) = active_tele.take() {
                let _ = prev.complete_run(Complete { status: Some("completed".into()), samples_processed: Some(seq), ..Default::default() }, json!({}));
            }
            let rid = tinyml::Telemetry::new_run_id();
            if let Ok(mut t) = tinyml::Telemetry::new(&context.device.device_id, &rid) {
                let _ = t.start_run(
                    tinyml::Start {
                        run_name: Some("P3 D3 Serial Replay".into()),
                        mode: Some("replay".into()),
                        ..Default::default()
                    },
                    json!({"mode": "replay", "synthetic": false}),
                );
                active_tele = Some(t);
                seq = 0;
                println!("ACK,START");
            }
        } else if line == "STOP" {
            if let Some(mut prev) = active_tele.take() {
                let _ = prev.complete_run(Complete { status: Some("completed".into()), samples_processed: Some(seq), ..Default::default() }, json!({}));
            }
            println!("ACK,STOP");
        } else if let Some((cid, g1_t, eth_t, x)) = parse_sample(&line) {
            if active_tele.is_none() {
                let rid = tinyml::Telemetry::new_run_id();
                if let Ok(mut t) = tinyml::Telemetry::new(&context.device.device_id, &rid) {
                    let _ = t.start_run(tinyml::Start { run_name: Some("P3 D3 Serial Replay".into()), mode: Some("replay".into()), ..Default::default() }, json!({"mode": "replay", "synthetic": false}));
                    active_tele = Some(t);
                    seq = 0;
                }
            }
            if let Some(ref mut t) = active_tele {
                seq += 1;
                let m = if cid == 0 { &MODEL_CO } else { &MODEL_ME };
                let t0 = Instant::now();
                let pred = inferensi_int8(m, &x);
                let inf_us = (t0.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
                publish_reg_sample(t, &format!("ser-{:04}", seq), cid, g1_t, eth_t, &x, pred, inf_us);
                println!("ACK,{},{:.2},{:.2},{:.1}", seq, pred[0], pred[1], inf_us);
            }
        }
    }
}
