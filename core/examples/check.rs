//! 네이티브 점검: cargo run --release --example check
//! 위상 제어 루프(동기 위상 = 램프에 필요한 에너지)로 양성자 램프와 전자 에너지 한계를 본다.
use accel_core::*;
use std::f64::consts::PI;

const CQ: f64 = 0.299_792_458;

fn ramp(name: &str, sp_pos: Species, sp_neg: Species, rho: f64, p_inj: f64, p_top: f64, v: f64, k: f64, de_turn: f64, turns: usize, q: f64) {
    let c = core_mut();
    c.species[0] = sp_pos;
    c.species[1] = sp_neg;
    c.n = 0; c.lost = 0; c.t = 0.0; c.phase = 0.0;
    c.rho_real = rho;
    let m = sp_pos.m;
    let mut p = p_inj;
    c.b0 = p / (CQ * rho);
    let nb = 4; let npb = 150;
    for b in 0..nb {
        let ds = b as f64 * CIRC / nb as f64;
        c.bunch(b * npb, npb, 0, H + ds, 1.0, 0.003, 4e-5, 0.4, 2e-4, p);
        c.bunch((nb + b) * npb, npb, 1, H - ds, -1.0, 0.003, 4e-5, 0.4, 2e-4, p);
    }
    let dt = 0.25;
    let spt = (CIRC / dt).round() as u32;
    let chunk = 50u32;
    let per_turn = spt / chunk;
    for turn in 0..turns {
        for _ in 0..per_turn {
            let e = (p * p + m * m).sqrt();
            let u0 = k * sp_pos.cgamma * e.powi(4) / rho; // 바퀴당 복사 손실 (시간 압축 K 포함)
            let de_ramp = if p < p_top { (de_turn * e).min(p_top - p) } else { 0.0 };
            let dp_turn = de_ramp * e / p;
            let need = de_ramp + u0;
            let vv = if v < 0.0 { -v * e } else { v }; // 음수 = E 에 비례하는 RF 프로그램
            let sphi = need / vv;
            let phi_s = if sphi >= 1.0 { PI / 2.0 } else { PI - sphi.asin() };
            // 램프: 위상 루프가 감당할 수 있는 만큼만 B 를 올린다고 가정하지 않고, 프로그램대로 올린다
            p += dp_turn / per_turn as f64;
            c.b0 = p / (CQ * rho);
            let es = (p * p + m * m).sqrt();
            c.beta_s = p / es;
            c.v_rf = vv; c.h_rf = 4.0; c.sr_k = k; c.quantum = q; c.phi_s = phi_s;
            c.step(chunk, dt);
        }
        if turn % (turns / 8).max(1) == 0 || turn == turns - 1 {
            let alive: Vec<usize> = (0..c.n).filter(|&i| c.alive[i] == 1).collect();
            let md = alive.iter().map(|&i| c.out[i * 4 + 3] as f64).sum::<f64>() / alive.len().max(1) as f64;
            let sd = (alive.iter().map(|&i| (c.out[i * 4 + 3] as f64 - md).powi(2)).sum::<f64>() / alive.len().max(1) as f64).sqrt();
            let e = (p * p + m * m).sqrt();
            let u0 = sp_pos.cgamma * e.powi(4) / rho;
            println!("{} {:3}바퀴: E_s={:7.2} GeV  살아있음 {:4}/{}  δ평균 {:+.1e} σδ {:.1e}  U0(실제)={:.3} GeV/바퀴", name, turn + 1, e, alive.len(), c.n, md, sd, u0);
        }
    }
}

fn main() {
    let mp = 0.938_272;
    let me = 0.000_510_999;
    let cg = 8.846e-5;
    // 테바트론: 150 GeV 주입, 화면 RF 1.2 GV, 바퀴당 0.6 GeV (sin φs = 0.5)
    ramp("p p̄ ", Species { q: 1.0, m: mp, cgamma: cg * (me / mp).powi(4) }, Species { q: -1.0, m: mp, cgamma: cg * (me / mp).powi(4) },
         754.0, 150.0, 980.0, -0.004, 1.0, 0.002, 1000, 1.0);
    // LEP: 80 GeV → 110 GeV 목표, V = 3.6 GV 와 복사 모두 K = 0.02 배 → 약 105 GeV 에서 복사가 RF 를 넘어선다
    ramp("e⁺e⁻", Species { q: 1.0, m: me, cgamma: cg }, Species { q: -1.0, m: me, cgamma: cg },
         3026.0, 90.0, 110.0, 3.6 * 0.05, 0.05, 0.0005, 600, 0.15);
}
