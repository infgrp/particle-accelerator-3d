//! 입자가속기 연산 코어 (Rust → WebAssembly)
//!
//! - 고리: 원호 4개(R = 60 m, 교대 기울기 복합 자석) + 직선 4개(L = 36 m, 사중극 쌍)
//! - 입자: 상대론적 Boris 적분  du/dτ = (q/m)(E + 0.2998 β×B),  u = γβ = p/(mc),  τ = ct [m]
//! - RF 공동(북쪽 직선 가운데 6 m): E = (V/ℓ) sin φ(t), φ̇ = h·2πβ_s/C  → 위상 안정성으로 다발이 유지
//! - 싱크로트론 복사: dE = K·C_γ E⁴ κ² R/(2π ρ_real) ds  + 양자 요동(방출 광자의 통계)
//! - 검출기: 솔레노이드(3.8 T) 안의 나선 궤적, 철 되돌이 자기장, 뮤온의 에너지 손실
//!
//! wasm-bindgen 없이 extern "C" 함수와 선형 메모리 포인터만으로 JS 와 주고받는다.

#![allow(static_mut_refs)]

use std::f64::consts::PI;

// ── 고리 기하 (prep/lattice.py 와 같은 값) ──
pub const R: f64 = 60.0;
pub const L: f64 = 36.0;
pub const H: f64 = L / 2.0;
pub const NCELL: usize = 12;
pub const QUAD_LEN: f64 = L + R * PI / 2.0;
pub const CIRC: f64 = 4.0 * QUAD_LEN;
const SEG_ANG: f64 = (PI / 2.0) / (2 * NCELL) as f64;
const RF_HALF: f64 = 2.0; // 공동 반길이
const RF_POS: f64 = 0.0; // 직선 가운데
pub const N_CAV: f64 = 3.0; // RF 공동이 있는 직선 수 (동·북·서)
const W_D: f64 = 0.35; // 쌍극 가장자리 장 폭 [m]
const W_G: f64 = 0.2; // 기울기(사중극 성분) 가장자리 폭 [m]

/// 가장자리 장 계단: d < 0 → 0, d > 0 → 1, 폭 w
#[inline]
fn edge(d: f64, w: f64) -> f64 {
    0.5 * (1.0 + (d / w).tanh())
}
const CQ: f64 = 0.299_792_458; // GeV/(T·m)
/// 검출기 솔레노이드 코일 반길이 [m] (detector.ts 의 코일 껍질과 같음)
const COIL_HALF: f64 = 3.4;
/// 되돌이 요크 철판 (r₀, r₁) [m] — detector.ts 와 같음
const IRON_SLABS: [(f64, f64); 4] = [(3.55, 3.95), (4.55, 5.05), (5.65, 6.15), (6.6, 6.95)];

const MAXP: usize = 1 << 16;
const MAXE: usize = 1024;
const MAXT: usize = 8192;

#[derive(Clone, Copy)]
pub struct Species {
    pub q: f64,      // 전하 [e]
    pub m: f64,      // 질량 [GeV]
    pub cgamma: f64, // C_γ [m/GeV³]
}

pub struct Core {
    pub n: usize,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    pub sp: Vec<u8>,
    pub alive: Vec<u8>,
    pub out: Vec<f32>,
    pub emit: Vec<f32>,
    pub n_emit: usize,
    pub track: Vec<f32>,
    pub species: [Species; 4],
    // 매개변수
    pub b0: f64,      // 쌍극 자기장 [T] (실제 장치 값)
    pub rho_real: f64,
    pub ka: f64,
    pub kq: f64,
    pub kq2: f64,
    pub kn: f64, // 약한 집속 장 지수 항: k = −n/R²
    pub ap_arc: f64,
    pub ap_str: f64,
    pub v_rf: f64, // [GV] (화면용, 실제의 K 배)
    pub h_rf: f64,
    pub phase: f64, // RF 시계 (동기 입자가 공동 가운데에 올 때 0)
    pub phi_s: f64, // 동기 위상
    pub beta_s: f64,
    pub sr_k: f64, // 시간 압축 K
    pub quantum: f64,
    pub emit_k: f64,
    pub t: f64,
    pub lost: u32,
    pub energy_gain: f64, // 직전 step 동안 RF 가 준 에너지 합 [GeV]
    pub energy_sr: f64,   // 직전 step 동안 복사로 잃은 에너지 합 [GeV]
    rng: u64,
}

static mut CORE: Option<Core> = None;

fn core() -> &'static mut Core {
    unsafe {
        if CORE.is_none() {
            CORE = Some(Core::new());
        }
        CORE.as_mut().unwrap()
    }
}

impl Core {
    pub fn new() -> Self {
        let e = Species { q: 1.0, m: 0.938_272, cgamma: 0.0 };
        Core {
            n: 0,
            x: vec![0.0; MAXP],
            y: vec![0.0; MAXP],
            z: vec![0.0; MAXP],
            ux: vec![0.0; MAXP],
            uy: vec![0.0; MAXP],
            uz: vec![0.0; MAXP],
            sp: vec![0; MAXP],
            alive: vec![0; MAXP],
            out: vec![0.0; MAXP * 4],
            emit: vec![0.0; MAXE * 8],
            n_emit: 0,
            track: vec![0.0; MAXT * 4],
            species: [e; 4],
            b0: 1.0,
            rho_real: 754.0,
            ka: 0.0,
            kq: 0.0,
            kq2: 0.0,
            kn: -0.45 / (R * R),
            ap_arc: 0.30,
            ap_str: 0.35,
            v_rf: 0.0,
            h_rf: 4.0,
            phase: 0.0,
            phi_s: PI,
            beta_s: 1.0,
            sr_k: 1.0,
            quantum: 1.0,
            emit_k: 0.0,
            t: 0.0,
            lost: 0,
            energy_gain: 0.0,
            energy_sr: 0.0,
            rng: 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn rand(&mut self) -> f64 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn gauss(&mut self) -> f64 {
        let u1 = self.rand().max(1e-300);
        let u2 = self.rand();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// 화면 자기장 [T·(ρ_real/R)] — 고리를 R = 60 m 로 줄였으므로 같은 운동량이 같은 곡률을 갖게 키운 값
    fn bscene(&self) -> f64 {
        self.b0 * self.rho_real / R
    }
}

// ── 설계 궤도 ──

/// 사분면 0 → q 회전: (x, z) → (−z, x) 를 q 번
fn rot(q: usize, x: f64, z: f64) -> (f64, f64) {
    let (mut a, mut b) = (x, z);
    for _ in 0..(q % 4) {
        let t = a;
        a = -b;
        b = t;
    }
    (a, b)
}

/// s(0..C) → (위치 x, z, 접선 tx, tz, 바깥 법선 nx, nz)
pub fn orbit(s: f64) -> [f64; 6] {
    let s = s.rem_euclid(CIRC);
    let q = (s / QUAD_LEN) as usize;
    let sl = s - q as f64 * QUAD_LEN;
    let (px, pz, tx, tz, nx, nz);
    if sl < L {
        px = -H + sl;
        pz = -H - R;
        tx = 1.0;
        tz = 0.0;
        nx = 0.0;
        nz = -1.0;
    } else {
        let a = -PI / 2.0 + (sl - L) / R;
        px = H + R * a.cos();
        pz = -H + R * a.sin();
        tx = -a.sin();
        tz = a.cos();
        nx = a.cos();
        nz = a.sin();
    }
    let (px, pz) = rot(q, px, pz);
    let (tx, tz) = rot(q, tx, tz);
    let (nx, nz) = rot(q, nx, nz);
    [px, pz, tx, tz, nx, nz]
}

/// 자기장(화면 단위, Tesla 꼴)과 구멍 반지름. 바깥이면 None.
/// 반환: (bx, by, bz, 구멍 반지름, 횡 거리², rf 영역 여부)
#[inline]
fn field(c: &Core, x: f64, y: f64, z: f64) -> (f64, f64, f64, f64, f64, f64, f64) {
    let b0 = c.bscene();
    let ax = x.abs();
    let az = z.abs();
    if ax <= H || az <= H {
        // 직선: 진행 좌표 a, 바깥 거리 xo, 바깥 법선 (nx, nz)
        // (진행 좌표 a, 바깥 거리, 바깥 법선, 빔 1 접선, RF 공동 있음)
        let (a, xo, nx, nz, tx, tz, cav) = if ax <= H && z < -H {
            (x, -z - (H + R), 0.0, -1.0, 1.0, 0.0, false) // S0: 검출기
        } else if ax <= H && z > H {
            (-x, z - (H + R), 0.0, 1.0, -1.0, 0.0, true) // S2
        } else if x > H {
            (z, x - (H + R), 1.0, 0.0, 0.0, 1.0, true) // S1
        } else {
            (-z, -x - (H + R), -1.0, 0.0, 0.0, -1.0, true) // S3
        };
        let aa = a.abs();
        // 사중극 (가장자리 장 포함) + 원호 쪽 쌍극 가장자리 장
        let (mut k, mut fd) = (0.0, 0.0);
        if aa > 9.0 {
            k = c.kq * (edge(aa - 15.0, W_G) - edge(aa - 17.0, W_G))
                + c.kq2 * (edge(aa - 10.0, W_G) - edge(aa - 12.0, W_G));
            fd = edge(aa - H, W_D);
        }
        let g = b0 * R * k;
        let by = g * xo + b0 * fd;
        let bo = g * y;
        let rf = if cav && (aa - RF_POS).abs() <= RF_HALF { 1.0 } else { 0.0 };
        return (bo * nx, by, bo * nz, c.ap_str, xo * xo + y * y, rf * tx, rf * tz);
    }
    // 원호
    let cx = if x > 0.0 { H } else { -H };
    let cz = if z > 0.0 { H } else { -H };
    let dx = x - cx;
    let dz = z - cz;
    let r = (dx * dx + dz * dz).sqrt();
    let start = match (x > 0.0, z > 0.0) {
        (true, false) => -PI / 2.0,
        (true, true) => 0.0,
        (false, true) => PI / 2.0,
        (false, false) => PI,
    };
    let th = (dz.atan2(dx) - start).rem_euclid(2.0 * PI);
    // 교대 기울기: F 칸(짝수) +, D 칸(홀수) − ; 칸 경계는 tanh 로 이어 적분 세기를 보존
    let ls = SEG_ANG * R;
    let d = th * R;
    let j = ((d / ls) as i64).clamp(0, 2 * NCELL as i64 - 1);
    let u = d - j as f64 * ls;
    let sg = |i: i64| -> f64 {
        if i < 0 || i >= 2 * NCELL as i64 { 0.0 } else if i % 2 == 0 { 1.0 } else { -1.0 }
    };
    let e1 = edge(u, W_G);
    let e2 = edge(u - ls, W_G);
    let fa = edge(th * R, W_D) * edge((PI / 2.0 - th) * R, W_D);
    let k = c.ka * (sg(j) * (e1 - e2) + sg(j - 1) * (1.0 - e1) + sg(j + 1) * e2) + c.kn * fa;
    let xo = r - R;
    let by = b0 * (fa + k * R * xo);
    // ∇·B = 0 이 되도록 B_r ∝ 1/r  ( (1/r)∂(r B_r)/∂r = 0 ) — 발산이 있으면 진동이 저절로 커진다
    let br = b0 * k * R * y * (R / r);
    (br * dx / r, by, br * dz / r, c.ap_arc, xo * xo + y * y, 0.0, 0.0)
}

impl Core {
    pub fn step(&mut self, nsteps: u32, dt: f64) {
        let n = self.n;
        let omega = self.h_rf * 2.0 * PI * self.beta_s / CIRC;
        let e0 = self.v_rf / N_CAV / (2.0 * RF_HALF); // 전체 전압을 공동 수로 나눔
        let geo = CQ;
        let mut gain = 0.0;
        let mut srl = 0.0;
        let sr_on = self.sr_k > 0.0;
        for i in 0..n {
            if self.alive[i] == 0 {
                continue;
            }
            let spc = self.species[self.sp[i] as usize];
            let qm = spc.q / spc.m;
            let (mut x, mut y, mut z) = (self.x[i], self.y[i], self.z[i]);
            let (mut ux, mut uy, mut uz) = (self.ux[i], self.uy[i], self.uz[i]);
            let mut dead = false;
            for s in 0..nsteps {
                // 반 표류 (2차 대칭 Boris: 장은 반 걸음 위치에서)
                let g0 = (1.0 + ux * ux + uy * uy + uz * uz).sqrt();
                let hd = 0.5 * dt / g0;
                x += ux * hd;
                y += uy * hd;
                z += uz * hd;
                let (bx, by, bz, ap, r2, etx, etz) = field(self, x, y, z);
                if r2 > ap * ap {
                    dead = true;
                    break;
                }
                // 전기장 (RF) — 북쪽 직선에서 빔 1 진행 방향 = −x
                let rf = etx != 0.0 || etz != 0.0;
                let (mut ex, mut ez) = (0.0, 0.0);
                if rf {
                    // E = (V/ℓ) sin φ · (빔 1 진행 방향) — 반대로 도는 반입자도 같은 위상에서 에너지를 얻는다
                    let ph = self.phase + omega * (s as f64 + 0.5) * dt + self.phi_s;
                    let e = e0 * ph.sin();
                    ex = e * etx;
                    ez = e * etz;
                }
                // Boris: 반 전기 걷어차기 → 자기 회전 → 반 전기 걷어차기
                let h = 0.5 * qm * dt;
                let mut umx = ux + h * ex;
                let umy = uy;
                let umz = uz + h * ez;
                let g = (1.0 + umx * umx + umy * umy + umz * umz).sqrt();
                let f = qm * geo * dt / (2.0 * g);
                let (tx, ty, tz) = (f * bx, f * by, f * bz);
                let t2 = tx * tx + ty * ty + tz * tz;
                let (sx, sy, sz) = (2.0 * tx / (1.0 + t2), 2.0 * ty / (1.0 + t2), 2.0 * tz / (1.0 + t2));
                let (vpx, vpy, vpz) = (
                    umx + (umy * tz - umz * ty),
                    umy + (umz * tx - umx * tz),
                    umz + (umx * ty - umy * tx),
                );
                umx += vpy * sz - vpz * sy;
                let umy2 = umy + (vpz * sx - vpx * sz);
                let umz2 = umz + (vpx * sy - vpy * sx);
                let e_before = spc.m * (1.0 + ux * ux + uy * uy + uz * uz).sqrt();
                ux = umx + h * ex;
                uy = umy2;
                uz = umz2 + h * ez;
                let u2 = ux * ux + uy * uy + uz * uz;
                let mut gam = (1.0 + u2).sqrt();
                if rf {
                    gain += spc.m * gam - e_before;
                }
                // 싱크로트론 복사 (곡률 κ = 0.2998 |q| |β̂×B| / p)
                if sr_on && spc.cgamma > 0.0 {
                    let um = u2.sqrt();
                    let (bhx, bhy, bhz) = (ux / um, uy / um, uz / um);
                    let cx = bhy * bz - bhz * by;
                    let cy = bhz * bx - bhx * bz;
                    let cz = bhx * by - bhy * bx;
                    let bperp = (cx * cx + cy * cy + cz * cz).sqrt();
                    let p = spc.m * um;
                    let kappa = geo * spc.q.abs() * bperp / p;
                    if kappa > 0.0 {
                        let e = spc.m * gam;
                        let kr = kappa * R / self.rho_real;
                        let ec = 1.5 * 1.973_27e-16 * gam.powi(3) * kr; // 임계 광자 에너지 [GeV]
                        let mut de = self.sr_k * spc.cgamma * e.powi(4) * kappa * kappa * R
                            / (2.0 * PI * self.rho_real)
                            * dt;
                        // 양자 요동: 분산 = dE·1.323·ε_c, ε_c = (3/2)ħc γ³ κ_real
                        if self.quantum > 0.0 {
                            de += (de * 1.323 * ec).sqrt() * self.gauss() * self.quantum;
                        }
                        let e2 = (e - de).max(spc.m * 1.000_001);
                        srl += e - e2;
                        let p2 = (e2 * e2 - spc.m * spc.m).sqrt();
                        let sc = p2 / p;
                        ux *= sc;
                        uy *= sc;
                        uz *= sc;
                        gam = e2 / spc.m;
                        // 화면용 광자 기록 (확률 ∝ 잃은 에너지 비율)
                        if self.emit_k > 0.0 && self.n_emit < MAXE {
                            let pr = self.emit_k * de / e;
                            if self.rand() < pr {
                                let k = self.n_emit * 8;
                                self.emit[k] = x as f32;
                                self.emit[k + 1] = y as f32;
                                self.emit[k + 2] = z as f32;
                                self.emit[k + 3] = bhx as f32;
                                self.emit[k + 4] = bhy as f32;
                                self.emit[k + 5] = bhz as f32;
                                self.emit[k + 6] = (ec * 1e6) as f32; // keV
                                self.emit[k + 7] = 0.0;
                                self.n_emit += 1;
                            }
                        }
                    }
                }
                let ig = 0.5 * dt / gam;
                x += ux * ig;
                y += uy * ig;
                z += uz * ig;
            }
            if dead {
                self.alive[i] = 0;
                self.lost += 1;
                if self.n_emit < MAXE {
                    let k = self.n_emit * 8;
                    self.emit[k] = x as f32;
                    self.emit[k + 1] = y as f32;
                    self.emit[k + 2] = z as f32;
                    let um = (ux * ux + uy * uy + uz * uz).sqrt();
                    self.emit[k + 3] = (ux / um) as f32;
                    self.emit[k + 4] = (uy / um) as f32;
                    self.emit[k + 5] = (uz / um) as f32;
                    self.emit[k + 6] = (spc.m * (1.0 + um * um).sqrt()) as f32;
                    self.emit[k + 7] = 1.0; // 1 = 벽에 부딪힘
                    self.n_emit += 1;
                }
            }
            self.x[i] = x;
            self.y[i] = y;
            self.z[i] = z;
            self.ux[i] = ux;
            self.uy[i] = uy;
            self.uz[i] = uz;
        }
        self.phase = (self.phase + omega * nsteps as f64 * dt).rem_euclid(2.0 * PI);
        self.t += nsteps as f64 * dt;
        self.energy_gain = gain;
        self.energy_sr = srl;
        self.write_out();
    }

    /// 화면용 출력: x, y, z, (E − E_s)/E_s   (잃은 입자는 w = −9)
    pub fn write_out(&mut self) {
        let ps = CQ * self.b0 * self.rho_real; // 설계 운동량 [GeV] (전하 1)
        for i in 0..self.n {
            let k = i * 4;
            self.out[k] = self.x[i] as f32;
            self.out[k + 1] = self.y[i] as f32;
            self.out[k + 2] = self.z[i] as f32;
            if self.alive[i] == 0 {
                self.out[k + 3] = -9.0;
            } else {
                let spc = self.species[self.sp[i] as usize];
                let u2 = self.ux[i] * self.ux[i] + self.uy[i] * self.uy[i] + self.uz[i] * self.uz[i];
                let e = spc.m * (1.0 + u2).sqrt();
                let es = (ps * ps + spc.m * spc.m).sqrt();
                self.out[k + 3] = ((e - es) / es) as f32;
            }
        }
    }

    /// 설계 궤도 s0 근처에 다발 하나를 놓는다. dir = +1(빔 1) / −1(빔 2)
    #[allow(clippy::too_many_arguments)]
    pub fn bunch(
        &mut self, start: usize, count: usize, sp: u8, s0: f64, dir: f64,
        sx: f64, sxp: f64, ss: f64, sd: f64, p0: f64,
    ) {
        let m = self.species[sp as usize].m;
        let end = (start + count).min(MAXP);
        for i in start..end {
            let s = s0 + ss * self.gauss();
            let o = orbit(s);
            let xo = sx * self.gauss();
            let yo = sx * self.gauss();
            let xp = sxp * self.gauss();
            let yp = sxp * self.gauss();
            let delta = sd * self.gauss();
            self.x[i] = o[0] + xo * o[4];
            self.y[i] = yo;
            self.z[i] = o[1] + xo * o[5];
            let (tx, tz) = (o[2] * dir, o[3] * dir);
            let (mut dx, mut dy, mut dz) = (tx + xp * o[4], yp, tz + xp * o[5]);
            let nn = (dx * dx + dy * dy + dz * dz).sqrt();
            dx /= nn;
            dy /= nn;
            dz /= nn;
            let u = p0 * (1.0 + delta) / m;
            self.ux[i] = u * dx;
            self.uy[i] = u * dy;
            self.uz[i] = u * dz;
            self.sp[i] = sp;
            self.alive[i] = 1;
        }
        self.n = self.n.max(end);
    }

    /// 검출기 안 궤적 (실제 크기 [m], 빔 축 = x). 반환: 점 개수
    /// field_mode: 0 = 중성(직선), 1 = 대전 입자
    #[allow(clippy::too_many_arguments)]
    pub fn trace(
        &mut self, px: f64, py: f64, pz: f64, q: f64, m: f64,
        bsol: f64, rsol: f64, rstop: f64, xstop: f64, iron_in: f64, iron_out: f64, ds: f64,
        x0: f64, y0: f64, z0: f64,
    ) -> usize {
        // (x0, y0, z0): 출발 꼭짓점 (충돌점 기준, 예: τ 붕괴 꼭짓점)
        let (mut x, mut y, mut z) = (x0, y0, z0);
        let (mut qx, mut qy, mut qz) = (px, py, pz);
        let mut n = 0usize;
        let push = |tr: &mut Vec<f32>, n: &mut usize, x: f64, y: f64, z: f64, e: f64| {
            if *n < MAXT {
                let k = *n * 4;
                tr[k] = x as f32;
                tr[k + 1] = y as f32;
                tr[k + 2] = z as f32;
                tr[k + 3] = e as f32;
                *n += 1;
            }
        };
        let e0 = (qx * qx + qy * qy + qz * qz + m * m).sqrt();
        push(&mut self.track, &mut n, x, y, z, e0);
        let mut step = 0;
        loop {
            let r = (y * y + z * z).sqrt();
            if r > rstop || x.abs() > xstop || step > 20000 {
                break;
            }
            let p = (qx * qx + qy * qy + qz * qz).sqrt();
            if p < 0.05 {
                break;
            }
            // 검출기 물질 지도 (detector.ts 의 그림과 같은 치수)
            //  자기장: 솔레노이드 안(r < rsol, |x| < 코일 반길이 3.4 m) +B,
            //          되돌이 자속은 철판 안에만 모인다: B_철 = −B · r_sol² / Σ(r₁² − r₀²) ≈ −1.8 T, 철판 사이 틈은 0
            //  에너지 손실 (최소 전리, GeV/m): PbWO₄ 1.02 · 황동 1.24 · 코일(알루미늄 위주) 0.5 · 철 1.14
            let ax = x.abs();
            let mut bx = 0.0;
            let mut dedx = 0.0;
            if q != 0.0 {
                if r < rsol && ax < COIL_HALF {
                    bx = bsol;
                }
                if r > 1.30 && r < 1.54 && ax < 2.9 {
                    dedx = 1.02;
                } else if r > 1.8 && r < 2.885 && ax < 3.0 && (r - 1.8) % 0.155 < 0.11 {
                    dedx = 1.24;
                } else if r > rsol && r < 3.3 && ax < COIL_HALF {
                    dedx = 0.5;
                } else if r > iron_in && r < iron_out && ax < 6.4 {
                    let mut area = 0.0;
                    let mut inside = false;
                    for (r0, r1) in IRON_SLABS {
                        area += r1 * r1 - r0 * r0;
                        if r > r0 && r < r1 {
                            inside = true;
                        }
                    }
                    if inside {
                        bx = -bsol * rsol * rsol / area;
                        dedx = 1.14;
                    }
                }
            }
            if bx != 0.0 {
                // dp/ds = 0.2998 q (p̂ × B) — 크기를 보존하는 회전
                let w = CQ * q * bx / p * ds; // 회전각 (축 x)
                let (c, s) = (w.cos(), w.sin());
                // p × x̂ 방향 회전: (qy, qz) 를 축 x 둘레로 −w
                let ny = qy * c + qz * s;
                let nz = -qy * s + qz * c;
                qy = ny;
                qz = nz;
            }
            if dedx > 0.0 {
                let e = (p * p + m * m).sqrt();
                let e2 = e - dedx * ds;
                if e2 <= m * 1.01 + 0.01 {
                    break;
                }
                let p2 = (e2 * e2 - m * m).sqrt();
                qx *= p2 / p;
                qy *= p2 / p;
                qz *= p2 / p;
            }
            let p = (qx * qx + qy * qy + qz * qz).sqrt();
            x += qx / p * ds;
            y += qy / p * ds;
            z += qz / p * ds;
            step += 1;
            if step % 4 == 0 {
                let e = (p * p + m * m).sqrt();
                push(&mut self.track, &mut n, x, y, z, e);
            }
        }
        let p = (qx * qx + qy * qy + qz * qz).sqrt();
        push(&mut self.track, &mut n, x, y, z, (p * p + m * m).sqrt());
        n
    }
}

// ── JS 에서 부르는 함수 ──

#[no_mangle]
pub extern "C" fn reset() {
    let c = core();
    c.n = 0;
    c.lost = 0;
    c.t = 0.0;
    c.phase = 0.0;
    c.n_emit = 0;
}

#[no_mangle]
pub extern "C" fn set_species(i: u32, q: f64, m: f64, cgamma: f64) {
    core().species[(i & 3) as usize] = Species { q, m, cgamma };
}

#[no_mangle]
pub extern "C" fn set_lattice(ka: f64, kq: f64, kq2: f64, kn: f64, ap_arc: f64, ap_str: f64, rho_real: f64) {
    let c = core();
    c.kn = kn;
    c.ka = ka;
    c.kq = kq;
    c.kq2 = kq2;
    c.ap_arc = ap_arc;
    c.ap_str = ap_str;
    c.rho_real = rho_real;
}

#[no_mangle]
pub extern "C" fn set_machine(b0: f64, v_rf: f64, h_rf: f64, beta_s: f64, sr_k: f64, quantum: f64, emit_k: f64, phi_s: f64) {
    let c = core();
    c.phi_s = phi_s;
    c.b0 = b0;
    c.v_rf = v_rf;
    c.h_rf = h_rf;
    c.beta_s = beta_s;
    c.sr_k = sr_k;
    c.quantum = quantum;
    c.emit_k = emit_k;
}

#[no_mangle]
pub extern "C" fn set_phase(ph: f64, t: f64) {
    let c = core();
    c.phase = ph;
    c.t = t;
}

#[no_mangle]
pub extern "C" fn seed(s: f64) {
    core().rng = (s as u64) | 1;
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn add_bunch(start: u32, count: u32, sp: u32, s0: f64, dir: f64, sx: f64, sxp: f64, ss: f64, sd: f64, p0: f64) {
    core().bunch(start as usize, count as usize, sp as u8, s0, dir, sx, sxp, ss, sd, p0);
}

#[no_mangle]
pub extern "C" fn step(nsteps: u32, dt: f64) {
    core().step(nsteps, dt);
}

#[no_mangle]
pub extern "C" fn clear_emit() {
    core().n_emit = 0;
}

#[no_mangle]
pub extern "C" fn n_emit() -> u32 {
    core().n_emit as u32
}

#[no_mangle]
pub extern "C" fn lost() -> u32 {
    core().lost
}

#[no_mangle]
pub extern "C" fn count() -> u32 {
    core().n as u32
}

#[no_mangle]
pub extern "C" fn time() -> f64 {
    core().t
}

#[no_mangle]
pub extern "C" fn phase() -> f64 {
    core().phase
}

#[no_mangle]
pub extern "C" fn rf_gain() -> f64 {
    core().energy_gain
}

#[no_mangle]
pub extern "C" fn sr_loss() -> f64 {
    core().energy_sr
}

#[no_mangle]
pub extern "C" fn out_ptr() -> *const f32 {
    core().out.as_ptr()
}

#[no_mangle]
pub extern "C" fn emit_ptr() -> *const f32 {
    core().emit.as_ptr()
}

#[no_mangle]
pub extern "C" fn track_ptr() -> *const f32 {
    core().track.as_ptr()
}

#[no_mangle]
pub extern "C" fn circumference() -> f64 {
    CIRC
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn trace(px: f64, py: f64, pz: f64, q: f64, m: f64, bsol: f64, rsol: f64, rstop: f64, xstop: f64, iron_in: f64, iron_out: f64, ds: f64, x0: f64, y0: f64, z0: f64) -> u32 {
    core().trace(px, py, pz, q, m, bsol, rsol, rstop, xstop, iron_in, iron_out, ds, x0, y0, z0) as u32
}

/// 네이티브 시험용
pub fn core_mut() -> &'static mut Core {
    core()
}
