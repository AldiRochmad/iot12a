//! Modul Inferensi Murni (Terpisah dari Jaringan & Akuisisi — Gambar 7.1 Panduan)
//! Tidak mengimpor modul jaringan apa pun agar kesetaraannya terhadap Python
//! dapat diuji langsung secara offline.

use crate::model::{RegModel, H1, H2, NUM_FEATURES, NUM_OUTPUTS};

#[inline]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// Inferensi regresi MLP terkuantisasi int8 (16 -> 24 -> 12 -> 2).
/// Mengembalikan prediksi [gas1_ppm, ethylene_ppm] >= 0.0.
pub fn inferensi_int8(m: &RegModel, raw_x: &[f32; NUM_FEATURES]) -> [f32; NUM_OUTPUTS] {
    let mut x = [0.0f32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {
        x[i] = (raw_x[i] - m.mean[i]) / m.std[i];
    }

    let mut h1 = [0.0f32; H1];
    for j in 0..H1 {
        let mut acc = m.b1[j];
        for i in 0..NUM_FEATURES {
            let w = (m.w1_q[i * H1 + j] as f32) * m.w1_s;
            acc += x[i] * w;
        }
        h1[j] = relu(acc);
    }

    let mut h2 = [0.0f32; H2];
    for j in 0..H2 {
        let mut acc = m.b2[j];
        for i in 0..H1 {
            let w = (m.w2_q[i * H2 + j] as f32) * m.w2_s;
            acc += h1[i] * w;
        }
        h2[j] = relu(acc);
    }

    let mut out = [0.0f32; NUM_OUTPUTS];
    for j in 0..NUM_OUTPUTS {
        let mut acc = m.b3[j];
        for i in 0..H2 {
            let w = (m.w3_q[i * NUM_OUTPUTS + j] as f32) * m.w3_s;
            acc += h2[i] * w;
        }
        out[j] = if acc > 0.0 { acc } else { 0.0 };
    }

    out
}
