"""고리 격자(lattice) 설계 — 선형 전달 행렬로 베타트론 튠·분산·운동량 압축을 구한다.

고리 = 원호 4개(반지름 R, 90°) + 직선 4개(길이 L).
원호: 교대 기울기 복합 자석(F, D 가 번갈아) — CERN PS 와 같은 강한 집속.
직선: 양 끝에 사중극 하나씩(가운데 30 m 는 비워 검출기·RF·유리 구간을 둔다).

사용: py -3.12 prep/lattice.py           → 후보 표
      py -3.12 prep/lattice.py --pick    → 고른 값의 튠·α 출력
"""
import sys
import numpy as np

R, L = 60.0, 36.0
NCELL = 12                     # 원호 하나의 FD 쌍 수
SEG = R * (np.pi / 2) / (2 * NCELL)
QL, QEND, GAP = 2.0, 1.0, 3.0   # 직선 사중극 길이, 끝에서 떨어진 거리, 쌍 사이 틈


def thick(K, l):
    if abs(K) < 1e-12:
        return np.array([[1, l], [0, 1.0]])
    if K > 0:
        s = np.sqrt(K)
        return np.array([[np.cos(s * l), np.sin(s * l) / s], [-s * np.sin(s * l), np.cos(s * l)]])
    s = np.sqrt(-K)
    return np.array([[np.cosh(s * l), np.sinh(s * l) / s], [s * np.sinh(s * l), np.cosh(s * l)]])


def thick3(K, l, h):
    """분산까지 담은 3×3 (x, x', δ). h = 1/ρ."""
    M = np.eye(3)
    M[:2, :2] = thick(K, l)
    if h:
        if K > 0:
            s = np.sqrt(K)
            M[0, 2] = h * (1 - np.cos(s * l)) / K
            M[1, 2] = h * np.sin(s * l) / s
        elif K < 0:
            s = np.sqrt(-K)
            M[0, 2] = h * (np.cosh(s * l) - 1) / (-K)
            M[1, 2] = h * np.sinh(s * l) / s
        else:
            M[0, 2] = h * l * l / 2
            M[1, 2] = h * l
    return M


def elements(ka, kq, kq2=None):
    """(길이, Kx, Ky, h) 목록 — 한 사분면(직선 + 원호). 직선 = 양 끝 사중극 쌍, 가운데 18 m 비움."""
    if kq2 is None:
        kq2 = -kq
    el = [(QEND, 0, 0, 0), (QL, kq, -kq, 0), (GAP, 0, 0, 0), (QL, kq2, -kq2, 0),
          (L - 2 * (QEND + 2 * QL + GAP), 0, 0, 0),
          (QL, kq2, -kq2, 0), (GAP, 0, 0, 0), (QL, kq, -kq, 0), (QEND, 0, 0, 0)]
    for _ in range(NCELL):
        el.append((SEG, 1 / R**2 + ka, -ka, 1 / R))
        el.append((SEG, 1 / R**2 - ka, ka, 1 / R))
    return el


def twiss_tune(Mq, el, plane):
    """사분면 행렬에서 주기 트위스 → 원소마다 위상 전진을 더해 고리 튠."""
    c = np.trace(Mq) / 2
    if abs(c) >= 1:
        return None
    s = np.sign(Mq[0, 1]) * np.sqrt(1 - c * c)
    b, a = Mq[0, 1] / s, (Mq[0, 0] - Mq[1, 1]) / (2 * s)
    mu, bmax = 0.0, b
    for l, kx, ky, h in el:
        K = kx if plane == 0 else ky
        n = 8
        for _ in range(n):
            M = thick(K, l / n)
            dmu = np.arctan2(M[0, 1], M[0, 0] * b - M[0, 1] * a)
            b2 = ((M[0, 0] * b - M[0, 1] * a) ** 2 + M[0, 1] ** 2) / b
            a2 = -((M[0, 0] * b - M[0, 1] * a) * (M[1, 0] * b - M[1, 1] * a) + M[0, 1] * M[1, 1]) / b
            b, a = b2, a2
            mu += dmu
            bmax = max(bmax, b)
    return 4 * mu / (2 * np.pi), bmax


def optics(ka, kq, kq2=None):
    el = elements(ka, kq, kq2)
    Mx, My, M3 = np.eye(2), np.eye(2), np.eye(3)
    for l, kx, ky, h in el:
        Mx = thick(kx, l) @ Mx
        My = thick(ky, l) @ My
        M3 = thick3(kx, l, h) @ M3
    tx, ty = twiss_tune(Mx, el, 0), twiss_tune(My, el, 1)
    if tx is None or ty is None:
        return None
    A = M3[:2, :2] - np.eye(2)
    D0 = np.linalg.solve(A, -M3[:2, 2])
    C = 4 * (L + R * np.pi / 2)
    v = np.array([D0[0], D0[1], 1.0])
    acc, dmax = 0.0, abs(D0[0])
    for l, kx, ky, h in el:
        n = 20
        for _ in range(n):
            v = thick3(kx, l / n, h) @ v
            acc += h * v[0] * l / n
            dmax = max(dmax, abs(v[0]))
    return tx[0], ty[0], 4 * acc / C, dmax, max(tx[1], ty[1])


if __name__ == "__main__":
    if "--pick" in sys.argv:
        print(optics(*map(float, sys.argv[2:5])))
        sys.exit()
    rows = []
    for ka in np.arange(0.006, 0.045, 0.002):
        for kq in np.arange(-0.2, 0.201, 0.02):
            for kq2 in np.arange(-0.2, 0.201, 0.02):
                o = optics(ka, kq, kq2)
                if o is None:
                    continue
                fx, fy = o[0] % 1, o[1] % 1
                if min(fx, 1 - fx, abs(fx - .5)) < 0.1 or min(fy, 1 - fy, abs(fy - .5)) < 0.1 or o[4] > 60:
                    continue
                rows.append((ka, kq, kq2) + o)
    rows.sort(key=lambda r: r[7])
    for r in rows[:30]:
        print("ka=%.3f kq=%+.2f kq2=%+.2f  nux=%.3f nuy=%.3f  alpha=%.4f  Dmax=%.2f  bmax=%.1f" % r)
