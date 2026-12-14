"""격자 최적화 — 베타 최댓값, 자연 색수차, 공명과의 거리를 함께 줄인다.

직선(36 m) = 끝 여유 + 사중극 Q1 + 틈 + 사중극 Q2 + 가운데 빈 곳(검출기·RF·유리관) + 대칭
원호(90°) = 교대 기울기 복합 자석 NCELL 쌍

사용: py -3.12 prep/lattice_opt.py
"""
import numpy as np
from scipy.optimize import differential_evolution

R, L = 60.0, 36.0
QEND = 1.0
FREE = 16.0   # 가운데 빈 곳 (±8 m) — 검출기 길이 15 m


def thick(K, l):
    if abs(K) < 1e-12:
        return np.array([[1, l], [0, 1.0]])
    if K > 0:
        s = np.sqrt(K)
        return np.array([[np.cos(s * l), np.sin(s * l) / s], [-s * np.sin(s * l), np.cos(s * l)]])
    s = np.sqrt(-K)
    return np.array([[np.cosh(s * l), np.sinh(s * l) / s], [s * np.sinh(s * l), np.cosh(s * l)]])


def elements(p, ncell):
    ka, kq, kq2, ql = p
    gap = (L - FREE) / 2 - QEND - 2 * ql
    if gap < 0.3:
        return None
    half = [(QEND, 0, 0, 0, 0), (ql, kq, -kq, 0, 1), (gap, 0, 0, 0, 0), (ql, kq2, -kq2, 0, 1), (FREE / 2, 0, 0, 0, 0)]
    el = half + half[::-1]
    seg = R * (np.pi / 2) / (2 * ncell)
    for _ in range(ncell):
        el.append((seg, 1 / R**2 + ka, -ka, 1 / R, 1))
        el.append((seg, 1 / R**2 - ka, ka, 1 / R, 1))
    return el


def plane(el, idx):
    M = np.eye(2)
    for e in el:
        M = thick(e[1 + idx], e[0]) @ M
    c = np.trace(M) / 2
    if abs(c) >= 0.98:
        return None
    s = np.sign(M[0, 1]) * np.sqrt(1 - c * c)
    b, a = M[0, 1] / s, (M[0, 0] - M[1, 1]) / (2 * s)
    mu, bmax, xi = 0.0, b, 0.0
    for e in el:
        l, K = e[0], e[1 + idx]
        n = 6
        for _ in range(n):
            Ms = thick(K, l / n)
            m11, m12, m21, m22 = Ms[0, 0], Ms[0, 1], Ms[1, 0], Ms[1, 1]
            dmu = np.arctan2(m12, m11 * b - m12 * a)
            b2 = ((m11 * b - m12 * a) ** 2 + m12**2) / b
            a2 = -((m11 * b - m12 * a) * (m21 * b - m22 * a) + m12 * m22) / b
            # 자연 색수차: −(1/4π) ∮ β K ds  (사분면 하나 × 4)
            xi -= (b + b2) / 2 * K * (l / n) / (4 * np.pi)
            b, a = b2, a2
            mu += dmu
            bmax = max(bmax, b)
    return 4 * mu / (2 * np.pi), bmax, 4 * xi


def res_dist(nu):
    f = nu % 1
    return min(abs(f - r) for r in (0, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1, 1 / 5, 2 / 5, 3 / 5, 4 / 5))


def cost(p, ncell):
    el = elements(p, ncell)
    if el is None:
        return 1e6
    X, Y = plane(el, 0), plane(el, 1)
    if X is None or Y is None:
        return 1e6
    nux, bx, xix = X
    nuy, by, xiy = Y
    pen = 0.0
    for nu in (nux, nuy, nux + nuy, nux - nuy):
        d = res_dist(nu)
        if d < 0.04:
            pen += (0.04 - d) * 4000
    return max(bx, by) + 3 * (abs(xix) + abs(xiy)) + pen


if __name__ == "__main__":
    best = []
    for ncell in (6, 8, 12):
        r = differential_evolution(cost, [(0.002, 0.12), (-0.4, 0.4), (-0.4, 0.4), (1.0, 2.5)], args=(ncell,),
                                   seed=1, maxiter=300, popsize=30, tol=1e-8, polish=True)
        el = elements(r.x, ncell)
        X, Y = plane(el, 0), plane(el, 1)
        print(f"NCELL={ncell}: ka={r.x[0]:.5f} kq={r.x[1]:+.5f} kq2={r.x[2]:+.5f} QL={r.x[3]:.3f}  cost={r.fun:.1f}")
        if X and Y:
            print(f"    ν=({X[0]:.3f},{Y[0]:.3f})  βmax=({X[1]:.1f},{Y[1]:.1f})  ξ=({X[2]:.1f},{Y[2]:.1f})")
