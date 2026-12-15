"""충돌 사건 생성기 (PYTHIA 를 흉내 낸 작은 몬테카를로) — NumPy 만 쓴다.

만드는 것
  data/events_pp.json   양성자–반양성자 √s = 1.96 TeV (테바트론) 사건 목록
  data/events_ee.json   전자–양전자 √s = 91.19 GeV(Z 공명), 200 GeV(W 쌍) 사건 목록
  data/masses.bin       불변 질량 표본 (Float32) — 히스토그램을 빠르게 채울 때
  data/masses.json      masses.bin 의 구간 정보

물리 (간단화)
  * 공명 질량: 상대론적 브라이트-위그너  (Z 91.1876/2.4952, W 80.377/2.085, H 125.25/0.0041, t 172.7/1.42)
  * 붕괴 각: Z/γ* → f f̄ 는 1 + cos²θ, H 는 스핀 0 이라 등방
            W → ℓν 는 V−A: 양성자–반양성자에서 W⁺ 의 ℓ⁺ 는 (1 − cos θ*)², W⁻ 의 ℓ⁻ 는 (1 + cos θ*)² (θ* = 양성자 방향과의 각)
            t → W b 의 W 는 세로 편극 F₀ = 0.70, 왼손 F_L = 0.30 → ℓ 각분포 ¾F₀ sin²θ + ⅜F_L (1 − cos θ)² (t 정지계에서 본 W 방향 기준)
  * 초기 상태 복사: β k^(β−1) · σ(s(1 − k)) (β ≈ 0.108) 에서 광자 에너지 비율 k 를 뽑는다
  * e⁺e⁻ → f f̄ (LEP1): γ·Z 교환 나무 수준 헬리시티 진폭 (sin²θ_W = 0.2312)
            dσ/dcos θ ∝ (1 + cos θ)² (|A_LL|² + |A_RR|²) + (1 − cos θ)² (|A_LR|² + |A_RL|²)
            → Z 봉우리의 앞뒤 비대칭(뮤온 A_FB ≈ 0.017, b 쿼크 ≈ 0.10)이 저절로 나온다
            바바 산란 e⁺e⁻ → e⁺e⁻ 는 t 채널(γ, Z)을 더한다: 같은 헬리시티 진폭에 1/t 항, LR 에는 s²|1/t + …|² 항
            → 앞쪽으로 크게 쏠린다. 검출기 안(|cos θ| < 0.9)에 들어오는 사건만 만든다
            쿼크 맛은 Z 부분 폭 비(N_c (g_L² + g_R²))로 고른다
  * τ 붕괴 (PDG 붕괴 비): e νν 17.8 %, μ νν 17.4 %, π ν 10.8 %, K ν 0.7 %, ρ(ππ⁰) ν 25.5 %,
            a₁ → π 2π⁰ ν 9.3 %, a₁ → 3π ν 9.0 %, 3π π⁰ ν 4.6 % (나머지 4.9 % 는 비율대로 나눔)
            렙톤 갈래는 미셸 스펙트럼, 하드론 갈래는 브라이트–비그너 ρ(775) · a₁(1230)
            τ 편극: Z → ττ 는 P_τ = −0.147 (τ⁺ 는 반대 헬리시티), W → τν 는 완전 편극
            τ 정지계 각분포 1 + α h cos θ, α = (m_τ² − 2m²)/(m_τ² + 2m²) (π: 1, ρ: 0.45, a₁: 0.12)
            τ 는 cτ = 87.03 μm × βγ × 지수 분포 만큼 날아가 붕괴한다 (LEP 에서 평균 2.2 mm) → 붕괴 꼭짓점을 JSON 에 싣는다
  * e⁺e⁻ → W⁺W⁻ (LEP2): t 채널 ν 교환 때문에 W⁻ 가 전자 방향으로 몰린다, dσ/dcos θ ∝ 1/(1 + β² − 2β cos θ)
            W 붕괴 비: e·μ 각 10.8 %, τ 10.8 %, 쿼크 67.6 %
  * 파톤 운동량 비율 x: 양성자 PDF 꼴 x^-1.3 (1-x)^3 에서 뽑아 세로 방향 부스트
  * 제트: 끈 조각화 흉내 — 에너지 비율 z 를 차례로 떼어 내 하드론(π±, π0→γγ, K±, p, n)을 만들고
          제트 축에 대해 가로 운동량 ~ 0.35 GeV 를 준다
  * 바탕 사건(언더라잉 이벤트): pT ~ exp(-pT/0.55), |η| < 3.5 인 부드러운 하드론
  * 검출기 번짐은 JS 쪽(검출기 시뮬레이션)에서 준다. 여기서는 참값.

좌표: z = 빔 축(빔 1 방향), (x, y) = 가로. 단위 GeV.
      빔 1 = 테바트론에서는 양성자, LEP 에서는 양전자 (가속기 화면의 빔 1 과 같다) → LEP 의 전자는 −z 로 간다.
"""
import json
import struct
import sys
import numpy as np

rng = np.random.default_rng(20261214)

M = {"e": 0.000511, "mu": 0.10566, "tau": 1.77686, "pi": 0.13957, "pi0": 0.13498, "K": 0.49368,
     "p": 0.93827, "n": 0.93957, "gamma": 0.0, "nu": 0.0, "b": 4.18, "c": 1.27, "q": 0.3, "g": 0.0}
PDG = {"e-": 11, "e+": -11, "mu-": 13, "mu+": -13, "tau-": 15, "tau+": -15, "nu": 12, "nubar": -12,
       "gamma": 22, "pi+": 211, "pi-": -211, "pi0": 111, "K+": 321, "K-": -321, "p": 2212, "pbar": -2212,
       "n": 2112, "Z": 23, "W+": 24, "W-": -24, "H": 25, "t": 6, "tbar": -6, "b": 5, "bbar": -5,
       "q": 1, "qbar": -1, "g": 21, "nu_e": 12, "nu_mu": 14, "nu_tau": 16}

MZ, GZ = 91.1876, 2.4952
MW, GW = 80.377, 2.085
MH, GH = 125.25, 0.0041
MT, GT = 172.69, 1.42


def bw(m0, g, lo=None, hi=None):
    """상대론적 브라이트-위그너에서 질량 하나 (역변환)."""
    lo = lo if lo is not None else max(0.0, m0 - 15 * g)
    hi = hi if hi is not None else m0 + 15 * g
    a, b = np.arctan((lo**2 - m0**2) / (m0 * g)), np.arctan((hi**2 - m0**2) / (m0 * g))
    u = rng.uniform(a, b)
    return np.sqrt(max(m0**2 + m0 * g * np.tan(u), 1e-6))


def lv(m, p3):
    return np.array([np.sqrt(m * m + p3 @ p3), *p3])


def boost(p4, beta):
    b2 = beta @ beta
    if b2 < 1e-16:
        return p4.copy()
    g = 1 / np.sqrt(1 - b2)
    bp = beta @ p4[1:]
    e = g * (p4[0] + bp)
    p = p4[1:] + ((g - 1) * bp / b2 + g * p4[0]) * beta
    return np.array([e, *p])


def sample_cos(w, wmax):
    """각분포 w(cos θ) (최댓값 wmax) 에서 cos θ 하나 (기각 표집)."""
    while True:
        c = rng.uniform(-1, 1)
        if rng.uniform(0, wmax) < w(c):
            return c


def frame(axis):
    """axis 를 z 로 하는 정규 직교 틀 (e1, e2, axis)."""
    a = axis / np.linalg.norm(axis)
    t = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    t /= np.linalg.norm(t)
    return t, np.cross(a, t), a


def two_body(M0, m1, m2, cos_law=False, ang=None, axis=None, cfix=None):
    """정지계 2체 붕괴. 1번 입자의 극각 분포:
    cfix → 정해 둔 cos θ, cos_law → 1+cos²θ (빔 축), ang=(w, wmax) → w(cos θ) (axis 기준, 없으면 빔 축), 셋 다 없으면 등방."""
    p = np.sqrt(max((M0**2 - (m1 + m2) ** 2) * (M0**2 - (m1 - m2) ** 2), 0)) / (2 * M0)
    if cfix is not None:
        c = cfix
    elif cos_law:
        c = sample_cos(lambda c: 1 + c * c, 2.0)
    elif ang is not None:
        c = sample_cos(*ang)
    else:
        c = rng.uniform(-1, 1)
    s = np.sqrt(1 - c * c)
    ph = rng.uniform(0, 2 * np.pi)
    e1, e2, e3 = frame(np.array([0, 0, 1.0]) if axis is None else axis)
    d = s * np.cos(ph) * e1 + s * np.sin(ph) * e2 + c * e3
    return lv(m1, p * d), lv(m2, -p * d)


def decay(parent4, m1, m2, cos_law=False, ang=None, axis=None, cfix=None):
    """parent4 정지계에서 2체 붕괴 후 실험실로. axis 는 실험실 방향 벡터(정지계에서도 같은 방향으로 본다)."""
    a, b = two_body(np.sqrt(max(parent4[0] ** 2 - parent4[1:] @ parent4[1:], 1e-12)), m1, m2, cos_law, ang, axis, cfix)
    beta = parent4[1:] / parent4[0]
    return boost(a, beta), boost(b, beta)


# V−A 각분포 (첫 입자 = 대전 렙톤)
VA_BACK = (lambda c: (1 - c) ** 2, 4.0)   # 축 반대쪽으로
VA_FWD = (lambda c: (1 + c) ** 2, 4.0)    # 축 쪽으로
F0_TOP, FL_TOP = 0.70, 0.30
TOP_W = (lambda c: 0.75 * F0_TOP * (1 - c * c) + 0.375 * FL_TOP * (1 - c) ** 2, 0.75)
# LEP2 W⁻ 는 주로 왼손(h = −1): ℓ⁻ 가 W 진행 방향으로. W⁺ 는 CP 로 같은 꼴
WW_LEP = (lambda c: 0.375 * 0.6 * (1 + c) ** 2 + 0.75 * 0.3 * (1 - c * c) + 0.375 * 0.1 * (1 - c) ** 2, 0.9)


class Event:
    def __init__(self, proc, sqrt_s):
        self.proc, self.sqrt_s = proc, sqrt_s
        self.parts = []   # [pdg, px, py, pz, E, parent, status(0=중간,1=최종)]
        self.vtx = {}     # 입자 번호 → 생성 꼭짓점 (x, y, z) [m] (없으면 충돌점)

    def add(self, pdg, p4, parent=-1, final=1):
        self.parts.append([int(pdg), *map(float, p4[1:]), float(p4[0]), parent, final])
        return len(self.parts) - 1

    def to_json(self):
        """한 입자 = [pdg, px, py, pz, E, 부모, 최종?] — 충돌점이 아닌 곳에서 생긴 입자는 뒤에 꼭짓점 x, y, z [m] 를 붙인다."""
        rows = []
        for i, q in enumerate(self.parts):
            r = [q[0], round(q[1], 3), round(q[2], 3), round(q[3], 3), round(q[4], 3), q[5], q[6]]
            if i in self.vtx:
                r += [round(float(v), 7) for v in self.vtx[i]]
            rows.append(r)
        return {"proc": self.proc, "rs": round(self.sqrt_s, 3), "p": rows}


# ── 제트 조각화 ──

def hadron_choice():
    r = rng.uniform()
    if r < 0.30:
        return "pi+"
    if r < 0.60:
        return "pi-"
    if r < 0.84:
        return "pi0"
    if r < 0.89:
        return "K+"
    if r < 0.94:
        return "K-"
    if r < 0.965:
        return "p"
    if r < 0.99:
        return "pbar"
    return "n"


def fragment(ev, p4, parent, heavy=False):
    """파톤 → 하드론 묶음. 에너지 비율을 차례로 떼고, 축 둘레로 가로 운동량을 준다."""
    E = p4[0]
    axis = p4[1:] / max(np.linalg.norm(p4[1:]), 1e-9)
    # 축에 수직인 두 단위 벡터
    t = np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0, 0])
    t /= np.linalg.norm(t)
    u = np.cross(axis, t)
    left = E
    n = 0
    while left > 0.6 and n < 40:
        z = rng.beta(1.0, 2.2 if not heavy or n else 0.7)
        e = max(left * z, 0.35)
        if left - e < 0.3:
            e = left
        name = hadron_choice()
        m = M["pi"] if name.startswith("pi") else M["K"] if name.startswith("K") else M["p"]
        pt = rng.exponential(0.35)
        ph = rng.uniform(0, 2 * np.pi)
        pl = np.sqrt(max(e * e - m * m - pt * pt, 0.01))
        p3 = pl * axis + pt * (np.cos(ph) * t + np.sin(ph) * u)
        h4 = lv(m, p3)
        if name == "pi0":
            idx = ev.add(PDG["pi0"], h4, parent, 0)
            g1, g2 = decay(h4, 0.0, 0.0)
            ev.add(PDG["gamma"], g1, idx)
            ev.add(PDG["gamma"], g2, idx)
        else:
            ev.add(PDG[name], h4, parent)
        left -= e
        n += 1


def underlying(ev, n_mean=18):
    n = rng.poisson(n_mean)
    for _ in range(n):
        pt = rng.exponential(0.55) + 0.1
        eta = rng.uniform(-3.5, 3.5)
        ph = rng.uniform(0, 2 * np.pi)
        name = hadron_choice()
        m = M["pi"] if name.startswith("pi") else M["K"] if name.startswith("K") else M["p"]
        p3 = np.array([pt * np.cos(ph), pt * np.sin(ph), pt * np.sinh(eta)])
        h4 = lv(m, p3)
        if name == "pi0":
            idx = ev.add(PDG["pi0"], h4, -1, 0)
            g1, g2 = decay(h4, 0.0, 0.0)
            ev.add(PDG["gamma"], g1, idx)
            ev.add(PDG["gamma"], g2, idx)
        else:
            ev.add(PDG[name], h4, -1)


def parton_x():
    while True:
        x = rng.uniform(1e-3, 1)
        if rng.uniform() < (x ** -1.3 * (1 - x) ** 3) / (1e-3 ** -1.3):
            return x


def hadron_boost(ev, mass, rs):
    """양성자 안 파톤 두 개로 질량 mass 를 만들 때의 세로 부스트 β_z (x1 x2 s = m²)."""
    tau = mass**2 / rs**2
    for _ in range(200):
        y = rng.normal(0, 1.1)
        x1, x2 = np.sqrt(tau) * np.exp(y), np.sqrt(tau) * np.exp(-y)
        if x1 < 1 and x2 < 1:
            return np.tanh(y)
    return 0.0


def kicked(m, beta_z, pt_sigma=6.0):
    """질량 m 인 공명을 가로 운동량(ISR 반동)과 세로 부스트로 놓는다."""
    pt = rng.exponential(pt_sigma)
    ph = rng.uniform(0, 2 * np.pi)
    rest = lv(m, np.array([pt * np.cos(ph), pt * np.sin(ph), 0.0]))
    return boost(rest, np.array([0, 0, beta_z]))


# ── 양성자–반양성자 과정 ──

def pp_Z(rs):
    ev = Event("Z_ll", rs)
    m = bw(MZ, GZ, 60, 120)
    Z = kicked(m, hadron_boost(ev, m, rs))
    iz = ev.add(PDG["Z"], Z, -1, 0)
    l = "mu" if rng.uniform() < 0.5 else "e"
    a, b = decay(Z, M[l], M[l], cos_law=True)
    ev.add(PDG[l + "-"], a, iz)
    ev.add(PDG[l + "+"], b, iz)
    underlying(ev)
    return ev


def pp_W(rs):
    ev = Event("W_lnu", rs)
    m = bw(MW, GW, 50, 110)
    W = kicked(m, hadron_boost(ev, m, rs))
    sgn = 1 if rng.uniform() < 0.5 else -1
    iw = ev.add(PDG["W+"] * sgn, W, -1, 0)
    l = "mu" if rng.uniform() < 0.5 else "e"
    # u d̄ → W⁺: ℓ⁺ 는 반양성자 쪽(−z)으로, d ū → W⁻: ℓ⁻ 는 양성자 쪽(+z)으로 (값 쿼크 근사)
    a, b = decay(W, M[l], 0.0, ang=VA_BACK if sgn > 0 else VA_FWD)
    ev.add(PDG[l + ("+" if sgn > 0 else "-")], a, iw)
    ev.add(PDG["nu"] * sgn, b, iw)
    underlying(ev)
    return ev


def pp_H_gg(rs):
    ev = Event("H_yy", rs)
    m = bw(MH, GH, 124.5, 126)
    H = kicked(m, hadron_boost(ev, m, rs), 12.0)
    ih = ev.add(PDG["H"], H, -1, 0)
    a, b = decay(H, 0.0, 0.0)
    ev.add(PDG["gamma"], a, ih)
    ev.add(PDG["gamma"], b, ih)
    underlying(ev, 24)
    return ev


def pp_H_4l(rs):
    ev = Event("H_ZZ_4l", rs)
    m = bw(MH, GH, 124.5, 126)
    H = kicked(m, hadron_boost(ev, m, rs), 12.0)
    ih = ev.add(PDG["H"], H, -1, 0)
    m1 = bw(MZ, GZ, 70, 105)
    m2 = rng.uniform(12, max(13, m - m1 - 1))
    Z1, Z2 = decay(H, m1, m2)
    for Zi, mi in ((Z1, m1), (Z2, m2)):
        iz = ev.add(PDG["Z"], Zi, ih, 0)
        l = "mu" if rng.uniform() < 0.5 else "e"
        a, b = decay(Zi, M[l], M[l], cos_law=True)
        ev.add(PDG[l + "-"], a, iz)
        ev.add(PDG[l + "+"], b, iz)
    underlying(ev, 24)
    return ev


def pp_tt(rs):
    ev = Event("ttbar", rs)
    mt1, mt2 = bw(MT, GT), bw(MT, GT)
    m = mt1 + mt2 + rng.exponential(60)
    sys4 = kicked(m, hadron_boost(ev, m, rs), 10.0)
    t1, t2 = decay(sys4, mt1, mt2)
    for t4, s in ((t1, 1), (t2, -1)):
        it = ev.add(PDG["t"] * s, t4, -1, 0)
        mw = bw(MW, GW, 60, 100)
        W, b = decay(t4, mw, M["b"])
        iw = ev.add(PDG["W+"] * s, W, it, 0)
        ib = ev.add(PDG["b"] * s, b, it, 0)
        fragment(ev, b, ib, heavy=True)
        if s > 0 and rng.uniform() < 0.6:  # 한쪽 W 는 렙톤으로 (렙톤+제트 채널)
            l = "mu" if rng.uniform() < 0.5 else "e"
            a, nu = decay(W, M[l], 0.0, ang=TOP_W, axis=-boost(t4, -W[1:] / W[0])[1:])  # 축 = t 정지계에서 본 W 방향
            ev.add(PDG[l + "+"], a, iw)
            ev.add(PDG["nu"], nu, iw)
        else:
            q1, q2 = decay(W, M["q"], M["q"])
            i1 = ev.add(PDG["q"], q1, iw, 0)
            i2 = ev.add(PDG["qbar"], q2, iw, 0)
            fragment(ev, q1, i1)
            fragment(ev, q2, i2)
    underlying(ev, 26)
    return ev


def pp_dijet(rs):
    ev = Event("dijet", rs)
    pt = 25 + rng.exponential(35)
    y1, y2 = rng.normal(0, 1.2), rng.normal(0, 1.2)
    ph = rng.uniform(0, 2 * np.pi)
    for y, s in ((y1, 1), (y2, -1)):
        p3 = np.array([s * pt * np.cos(ph), s * pt * np.sin(ph), pt * np.sinh(y)])
        q4 = lv(0.3, p3)
        name = "g" if rng.uniform() < 0.6 else "q"
        iq = ev.add(PDG[name], q4, -1, 0)
        fragment(ev, q4, iq)
    underlying(ev, 22)
    return ev


# ── 전자–양전자 과정 ──

# ── e⁺e⁻ → f f̄ : γ · Z 헬리시티 진폭 ──
SW2 = 0.2312
_SC = np.sqrt(SW2 * (1 - SW2))
# 페르미온 (T3, Q, N_c)
FERM = {"e": (-0.5, -1.0, 1), "mu": (-0.5, -1.0, 1), "tau": (-0.5, -1.0, 1),
        "u": (0.5, 2 / 3, 3), "c": (0.5, 2 / 3, 3), "d": (-0.5, -1 / 3, 3), "s": (-0.5, -1 / 3, 3), "b": (-0.5, -1 / 3, 3)}


def gZ(f, chir):
    T3, Q, _ = FERM[f]
    return ((T3 if chir == "L" else 0.0) - Q * SW2) / _SC


def ff_weight(c, s, f):
    """e⁻ 방향과 f 사이 각 cos θ 에서 dσ/dcos θ (공통 상수 뺌). f == "e" 이면 t 채널 포함(바바)."""
    Qe, Qf = -1.0, FERM[f][1]
    t = -s * (1 - c) / 2
    w = 0.0
    for i in "LR":
        for j in "LR":
            As = Qe * Qf / s + gZ("e", i) * gZ(f, j) / (s - MZ**2 + 1j * MZ * GZ)
            At = (Qe * Qe / t + gZ("e", i) * gZ("e", j) / (t - MZ**2)) if f == "e" else 0.0
            if i == j:
                w += (1 + c) ** 2 * abs(As + At) ** 2
            else:
                w += (1 - c) ** 2 * abs(As) ** 2 + (4 * abs(At) ** 2 if f == "e" else 0.0)
    return w * (FERM[f][2])


def ff_cos(s, f, cmax=1.0):
    cs = np.linspace(-cmax, cmax, 401)
    wmax = max(ff_weight(c, s, f) for c in cs) * 1.05
    while True:
        c = rng.uniform(-cmax, cmax)
        if rng.uniform(0, wmax) < ff_weight(c, s, f):
            return c


def quark_flavor(s):
    fl = ["u", "d", "s", "c", "b"]
    w = np.array([ff_weight(0.0, s, q) + ff_weight(0.5, s, q) + ff_weight(-0.5, s, q) for q in fl])
    return fl[rng.choice(5, p=w / w.sum())]


# ── τ 붕괴 ──
TAU_MODES = [("e", 17.82), ("mu", 17.39), ("pi", 10.82), ("K", 0.696), ("rho", 25.49),
             ("a1_1", 9.26), ("a1_3", 8.99), ("3pi_pi0", 4.62)]
_TW = np.array([m[1] for m in TAU_MODES])
_TW /= _TW.sum()
MRHO, GRHO, MA1, GA1 = 0.7753, 0.1474, 1.230, 0.420
P_TAU_Z = -0.147


def add_pi0(ev, p4, parent):
    i = ev.add(PDG["pi0"], p4, parent, 0)
    g1, g2 = decay(p4, 0.0, 0.0)
    ev.add(PDG["gamma"], g1, i)
    ev.add(PDG["gamma"], g2, i)


def add_rho(ev, r4, parent, charged, q):
    """ρ → π π (ρ± → π± π⁰, ρ⁰ → π⁺π⁻). 각분포는 ρ 스핀이 정해지지 않은 평균 → 등방."""
    if charged:
        a, b = decay(r4, M["pi"], M["pi0"])
        ev.add(PDG["pi+"] * q, a, parent)
        add_pi0(ev, b, parent)
    else:
        a, b = decay(r4, M["pi"], M["pi"])
        ev.add(PDG["pi+"], a, parent)
        ev.add(PDG["pi-"], b, parent)


C_TAU = 87.03e-6   # τ 의 cτ [m] (PDG: τ = 290.3 fs)


def tau_decay(ev, t4, it, q, h):
    """τ 를 날려 보낸 뒤 붕괴: 비행 거리 L = βγ cτ · (지수 분포), 방향 = τ 운동량.
    LEP 의 45.6 GeV τ 는 βγ ≈ 25.7 → 평균 2.2 mm. 붕괴로 생긴 입자(손자까지)는 모두 그 꼭짓점에서 출발한다."""
    n0 = len(ev.parts)
    _tau_products(ev, t4, it, q, h)
    p3 = t4[1:]
    L = np.linalg.norm(p3) / M["tau"] * C_TAU * rng.exponential(1.0)
    v = np.array(ev.vtx.get(it, (0.0, 0.0, 0.0))) + L * p3 / np.linalg.norm(p3)
    for i in range(n0, len(ev.parts)):
        ev.vtx[i] = tuple(v)


def _tau_products(ev, t4, it, q, h):
    """τ^q (q = ±1) 붕괴. h = 실효 헬리시티 (τ⁻ 의 헬리시티, τ⁺ 는 부호를 바꿔 넣는다): 대전 생성물이 h 쪽으로 쏠린다."""
    mode = TAU_MODES[rng.choice(len(TAU_MODES), p=_TW)][0]
    mt = M["tau"]
    ax = t4[1:]
    nut = PDG["nu_tau"] * (-q)          # τ⁻ → ν_τ, τ⁺ → ν̄_τ
    if mode in ("e", "mu"):
        # 미셸 스펙트럼 (질량 무시): dΓ ∝ x²[(3 − 2x) + h (1 − 2x) cos θ]
        while True:
            x, c = rng.uniform(0, 1), rng.uniform(-1, 1)
            if rng.uniform(0, 2.0) < x * x * ((3 - 2 * x) + h * (1 - 2 * x) * c):
                break
        El = max(x * mt / 2, M[mode] * 1.001)
        pl = np.sqrt(El * El - M[mode] ** 2)
        e1, e2, e3 = frame(ax)
        ph = rng.uniform(0, 2 * np.pi)
        sn = np.sqrt(1 - c * c)
        d = sn * np.cos(ph) * e1 + sn * np.sin(ph) * e2 + c * e3
        l_rest = lv(M[mode], pl * d)
        nn_rest = np.array([mt - El, *(-pl * d)])                 # ν ν̄ 쌍
        n1, n2 = decay(nn_rest, 0.0, 0.0)
        beta = t4[1:] / t4[0]
        ev.add(PDG[mode + ("-" if q < 0 else "+")], boost(l_rest, beta), it)
        ev.add(nut, boost(n1, beta), it)
        ev.add((PDG["nu_e"] if mode == "e" else PDG["nu_mu"]) * q, boost(n2, beta), it)  # τ⁻ → ν̄_ℓ
        return
    if mode in ("pi", "K"):
        mh = M[mode]
    elif mode == "rho":
        mh = bw(MRHO, GRHO, 2 * M["pi"] + 0.01, mt - 0.01)
    elif mode in ("a1_1", "a1_3"):
        mh = bw(MA1, GA1, MRHO, mt - 0.01)
    else:
        mh = rng.uniform(3 * M["pi"] + M["pi0"] + 0.02, mt - 0.02)
    al = (mt**2 - 2 * mh**2) / (mt**2 + 2 * mh**2)
    H, nu = decay(t4, mh, 0.0, ang=(lambda c: 1 + al * h * c, 1 + abs(al)), axis=ax)
    ev.add(nut, nu, it)
    if mode == "pi":
        ev.add(PDG["pi+"] * q, H, it)
    elif mode == "K":
        ev.add(PDG["K+"] * q, H, it)
    elif mode == "rho":
        add_rho(ev, H, it, True, q)
    elif mode == "a1_1":                 # a₁⁻ → ρ⁻ π⁰
        mr = bw(MRHO, GRHO, 2 * M["pi"] + 0.01, mh - M["pi0"] - 0.005)
        r, p0 = decay(H, mr, M["pi0"])
        add_rho(ev, r, it, True, q)
        add_pi0(ev, p0, it)
    elif mode == "a1_3":                 # a₁⁻ → ρ⁰ π⁻
        mr = bw(MRHO, GRHO, 2 * M["pi"] + 0.01, mh - M["pi"] - 0.005)
        r, pc = decay(H, mr, M["pi"])
        add_rho(ev, r, it, False, q)
        ev.add(PDG["pi+"] * q, pc, it)
    else:                                # 3π π⁰ : ρ⁰ ρ⁻ 위상 공간
        while True:
            m1 = rng.uniform(2 * M["pi"], mh - M["pi"] - M["pi0"])
            m2 = rng.uniform(M["pi"] + M["pi0"], mh - m1)
            if m1 + m2 < mh:
                break
        r0, rc = decay(H, m1, m2)
        add_rho(ev, r0, it, False, q)
        add_rho(ev, rc, it, True, q)


_SIG = {}


def sigma_hat(s, f):
    """f f̄ 전체 단면적 (상대값): σ(s) ∝ s ∫ w(cos θ) dcos θ  (바바는 |cos θ| < 0.9)."""
    cm = 0.9 if f == "e" else 1.0
    cs = np.linspace(-cm, cm, 61)
    return s * np.trapezoid([ff_weight(c, s, f) for c in cs], cs)


def isr_k(rs, f):
    """초기 상태 복사: 광자가 빔 에너지 비율 k 를 가져갈 확률 ∝ β k^(β−1) · σ(s(1−k)) (지수화한 연한 광자 근사).
    β = (2α/π)(ln(s/m_e²) − 1) ≈ 0.108. Z 봉우리에서는 k 가 크면 σ 가 급히 줄어 드물다."""
    s = rs * rs
    beta = 2 / 137.036 / np.pi * (np.log(s / M["e"] ** 2) - 1)
    if f not in _SIG:
        ks = np.linspace(0, 0.95, 400)
        sig = np.array([sigma_hat(s * (1 - k), f) for k in ks])
        _SIG[f] = (ks, sig, sig.max() * 1.02)
    ks, sig, smax = _SIG[f]
    while True:
        k = rng.uniform() ** (1 / beta)
        if k < 0.95 and rng.uniform(0, smax) < np.interp(k, ks, sig):
            return k


def ee_ff(rs, kind):
    """e+e- → Z/γ* → f f̄  (초기 상태 복사 ISR 포함)."""
    ev = Event("Z_" + kind, rs)
    fz = {"mumu": "mu", "ee": "e", "tautau": "tau"}.get(kind, "d")
    k = isr_k(rs, fz)
    if k < 1e-3:          # 45 MeV 보다 작은 광자는 보이지 않으므로 뺀다
        k = 0.0
    sp = rs * np.sqrt(1 - k)
    zsign = 1 if rng.uniform() < 0.5 else -1
    if k > 0:
        ev.add(PDG["gamma"], np.array([k * rs / 2, 0, 0, zsign * k * rs / 2]), -1)
    beta = np.array([0, 0, -zsign * k / (2 - k)])
    Zrest = np.array([sp, 0, 0, 0.0])
    Z = boost(Zrest, beta)
    iz = ev.add(PDG["Z"], Z, -1, 0)
    s_hat = sp * sp
    E_AXIS = np.array([0, 0, -1.0])          # 전자 빔 방향 (빔 1 = 양전자가 +z)
    if kind in ("mumu", "ee", "tautau"):
        l = {"mumu": "mu", "ee": "e", "tautau": "tau"}[kind]
        c = ff_cos(s_hat, l, 0.9 if l == "e" else 1.0)
        a, b = decay(Z, M[l], M[l], cfix=c, axis=E_AXIS)
        ia = ev.add(PDG[l + "-"], a, iz, 0 if l == "tau" else 1)
        ib = ev.add(PDG[l + "+"], b, iz, 0 if l == "tau" else 1)
        if l == "tau":
            # Z → τ⁺τ⁻ : τ⁻ 헬리시티 h (평균 P_τ), τ⁺ 는 반대 헬리시티 → 실효 h 는 둘 다 같다
            h = 1 if rng.uniform() < (1 + P_TAU_Z) / 2 else -1
            tau_decay(ev, a, ia, -1, h)
            tau_decay(ev, b, ib, +1, h)
    else:
        fq = quark_flavor(s_hat)
        c = ff_cos(s_hat, fq)
        a, b = decay(Z, M["q"], M["q"], cfix=c, axis=E_AXIS)
        # 가끔 글루온 방출 → 3제트
        if rng.uniform() < 0.25:
            frac = rng.uniform(0.15, 0.4)
            g4 = a * frac
            a = a * (1 - frac)
            # 글루온 방향을 조금 돌림
            rot = rng.normal(0, 0.5, 3)
            g3 = g4[1:] + np.linalg.norm(g4[1:]) * rot * 0.6
            g4 = lv(0.0, g3 / np.linalg.norm(g3) * g4[0])
            ig = ev.add(PDG["g"], g4, iz, 0)
            fragment(ev, g4, ig)
        ia = ev.add(PDG["q"], a, iz, 0)
        ib = ev.add(PDG["qbar"], b, iz, 0)
        fragment(ev, a, ia)
        fragment(ev, b, ib)
    return ev


def ee_WW(rs):
    ev = Event("WW", rs)
    m1, m2 = bw(MW, GW, 65, 95), bw(MW, GW, 65, 95)
    if m1 + m2 > rs - 1:
        m1 = m2 = (rs - 1) / 2
    tot = np.array([rs, 0, 0, 0.0])
    # 첫째 = W⁺ : t 채널 ν 교환으로 W⁻ 가 전자(−z) 쪽, 곧 W⁺ 는 양전자(+z) 쪽으로 몰린다
    beta = np.sqrt(max(1 - 4 * MW**2 / rs**2, 0.01))
    W1, W2 = decay(tot, m1, m2, ang=(lambda c: 1 / (1 + beta**2 - 2 * beta * c), 1 / (1 - beta) ** 2))
    for Wv, s in ((W1, 1), (W2, -1)):
        iw = ev.add(PDG["W+"] * s, Wv, -1, 0)
        r = rng.uniform()
        if r < 0.216:
            l = "mu" if rng.uniform() < 0.5 else "e"
            a, nu = decay(Wv, M[l], 0.0, ang=WW_LEP, axis=Wv[1:])
            ev.add(PDG[l + ("+" if s > 0 else "-")], a, iw)
            ev.add(PDG["nu"] * s, nu, iw)
        elif r < 0.324:
            # τ ν, τ → π ν
            a, nu = decay(Wv, M["tau"], 0.0, ang=WW_LEP, axis=Wv[1:])
            it = ev.add(PDG["tau+"] if s > 0 else PDG["tau-"], a, iw, 0)
            ev.add(PDG["nu_tau"] * s, nu, iw)
            # W 에서 나온 τ⁻ 는 왼손(h = −1), τ⁺ 는 오른손 → 실효 h = −1
            tau_decay(ev, a, it, s, -1)
        else:
            q1, q2 = decay(Wv, M["q"], M["q"])
            i1 = ev.add(PDG["q"], q1, iw, 0)
            i2 = ev.add(PDG["qbar"], q2, iw, 0)
            fragment(ev, q1, i1)
            fragment(ev, q2, i2)
    return ev


# ── 불변 질량 표본 ──

def inv_mass(ps):
    s = np.sum(ps, axis=0)
    return float(np.sqrt(max(s[0] ** 2 - s[1:] @ s[1:], 0)))


def mass_samples(n):
    """pp: 이중 렙톤(Z 봉우리 + 드렐-얀 연속), 이중 광자(H 봉우리 + 지수 바탕). ee: Z 모양선은 JS 에서."""
    out = {}
    # 이중 렙톤: 연속 1/m^3 + Z BW, 검출기 분해능 1.5 %
    ll = []
    for _ in range(n):
        if rng.uniform() < 0.75:
            m = bw(MZ, GZ, 40, 160)
        else:
            m = 40 * (1 - rng.uniform()) ** (-1 / 2)
        ll.append(m * (1 + rng.normal(0, 0.015)))
    out["mll"] = np.array([m for m in ll if 40 < m < 160], dtype=np.float32)
    # 이중 광자: 지수 바탕 + 2 % 신호, 분해능 1.2 %
    yy = []
    for _ in range(n):
        if rng.uniform() < 0.03:
            m = bw(MH, GH, 124, 127) * (1 + rng.normal(0, 0.012))
        else:
            m = 100 + rng.exponential(28)
        if 100 < m < 160:
            yy.append(m)
    out["myy"] = np.array(yy, dtype=np.float32)
    # 4 렙톤: ZZ 연속(>180) + H 봉우리 + Z→4ℓ(91)
    l4 = []
    for _ in range(n // 4):
        r = rng.uniform()
        if r < 0.25:
            m = bw(MH, GH, 124, 127) * (1 + rng.normal(0, 0.015))
        elif r < 0.45:
            m = bw(MZ, GZ, 80, 100) * (1 + rng.normal(0, 0.015))
        else:
            m = 2 * MZ + rng.exponential(60) + rng.normal(0, 4)
        if 70 < m < 400:
            l4.append(m)
    out["m4l"] = np.array(l4, dtype=np.float32)
    return out


def main(n_ev):
    rs_pp = 1960.0
    gens = [(pp_Z, 0.26), (pp_W, 0.22), (pp_dijet, 0.2), (pp_tt, 0.12), (pp_H_gg, 0.1), (pp_H_4l, 0.1)]
    w = np.array([g[1] for g in gens])
    w /= w.sum()
    pp = []
    for _ in range(n_ev):
        g = gens[rng.choice(len(gens), p=w)][0]
        pp.append(g(rs_pp).to_json())
    ee = []
    for _ in range(n_ev):
        r = rng.uniform()
        if r < 0.55:
            ee.append(ee_ff(91.1876, "qq").to_json())
        elif r < 0.65:
            ee.append(ee_ff(91.1876, "mumu").to_json())
        elif r < 0.72:
            ee.append(ee_ff(91.1876, "ee").to_json())
        elif r < 0.79:
            ee.append(ee_ff(91.1876, "tautau").to_json())
        else:
            ee.append(ee_WW(200.0).to_json())
    json.dump({"collider": "p pbar 1.96 TeV", "events": pp}, open("public/data/events_pp.json", "w"), separators=(",", ":"))
    json.dump({"collider": "e+ e- 91-200 GeV", "events": ee}, open("public/data/events_ee.json", "w"), separators=(",", ":"))
    ms = mass_samples(120000)
    meta, off = {}, 0
    with open("public/data/masses.bin", "wb") as f:
        for k, a in ms.items():
            f.write(a.tobytes())
            meta[k] = {"offset": off, "count": int(a.size)}
            off += a.size
    json.dump(meta, open("public/data/masses.json", "w"))
    print("pp", len(pp), "ee", len(ee), {k: v["count"] for k, v in meta.items()})
    # 검산: Z 사건의 렙톤 쌍 질량
    zs = [e for e in pp if e["proc"] == "Z_ll"]
    mm = []
    for e in zs[:50]:
        ls = [np.array([q[4], q[1], q[2], q[3]]) for q in e["p"] if abs(q[0]) in (11, 13) and q[6] == 1]
        if len(ls) >= 2:
            mm.append(inv_mass(ls[:2]))
    print("Z→ll 참값 질량 평균 %.2f (기대 91.19)" % np.mean(mm))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 360)
