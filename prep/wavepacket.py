"""충돌 순간의 파동함수 — 2차원 슈뢰딩거 방정식을 분할 연산자법(FFT)으로 푼다.

두 입자의 무게 중심은 원점에 고정되고, 상대 좌표 r = r_A − r_B 의 파동함수 ψ(r) 가
가운데의 짧은 거리 퍼텐셜(강한 상호작용을 흉내 낸 가우스 우물)에 산란한다.
화면에는 입자 A(+r/2)와 B(−r/2)의 확률 밀도를 겹쳐 보여 준다 → 두 덩어리가 다가와 부딪히고
간섭무늬를 남기며 고리 모양으로 퍼진다(구면파 = s 파 산란).

  iħ ∂ψ/∂t = [−ħ²/(2μ) ∇² + V(r)] ψ ,  ħ = μ = 1
  ψ(t+Δt) = e^{−iVΔt/2} F⁻¹ e^{−ik²Δt/2} F e^{−iVΔt/2} ψ(t)

출력: public/data/wave.bin  (프레임 × 128 × 128 × [밀도, 위상]) uint8
      public/data/wave.json (격자·프레임 정보)
"""
import json
import numpy as np

N = 256          # 계산 격자
NOUT = 128       # 저장 격자
Lbox = 80.0
FRAMES = 72
x = np.linspace(-Lbox / 2, Lbox / 2, N, endpoint=False)
dx = x[1] - x[0]
X, Y = np.meshgrid(x, x, indexing="ij")

k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(k, k, indexing="ij")
K2 = KX**2 + KY**2

# 상대 좌표 파동 묶음: 왼쪽(x = −24)에서 +x 로, 파수 k0
k0, sig = 2.2, 3.2
psi = np.exp(-((X + 24) ** 2 + Y**2) / (2 * sig**2)) * np.exp(1j * k0 * X)
psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx * dx)

# 짧은 거리 끌힘 우물 + 아주 가까운 곳의 반발 심 (핵력 모양)
r2 = X**2 + Y**2
V = -9.0 * np.exp(-r2 / (2 * 1.6**2)) + 14.0 * np.exp(-r2 / (2 * 0.55**2))

# 경계 흡수 (반사 방지)
edge = np.clip((np.abs(X) - (Lbox / 2 - 8)) / 8, 0, 1) + np.clip((np.abs(Y) - (Lbox / 2 - 8)) / 8, 0, 1)
absorb = np.exp(-3.0 * np.clip(edge, 0, 1) ** 2 * 0.05)

dt = 0.02
steps_per_frame = 16
eV = np.exp(-0.5j * V * dt)
eK = np.exp(-0.5j * K2 * dt)


def sample_AB(psi):
    """상대 좌표 ψ(r) → 입자 A(+r/2), B(−r/2) 의 밀도·위상 (NOUT 격자, 화면 반폭 = Lbox/4)."""
    s = np.linspace(-Lbox / 4, Lbox / 4, NOUT)
    SX, SY = np.meshgrid(s, s, indexing="ij")

    def at(px, py):
        # 실공간 격자 보간 (가장 가까운 점)
        ix = np.clip(np.round((px + Lbox / 2) / dx).astype(int), 0, N - 1)
        iy = np.clip(np.round((py + Lbox / 2) / dx).astype(int), 0, N - 1)
        return psi[ix, iy]

    a = at(2 * SX, 2 * SY)
    b = at(-2 * SX, -2 * SY)
    dens = np.abs(a) ** 2 + np.abs(b) ** 2
    ph = np.angle(a + b)
    return dens, ph


frames_d, frames_p = [], []
norms = []
for f in range(FRAMES):
    d, p = sample_AB(psi)
    frames_d.append(d)
    frames_p.append(p)
    norms.append(float(np.sum(np.abs(psi) ** 2) * dx * dx))
    for _ in range(steps_per_frame):
        psi = eV * psi
        psi = np.fft.ifft2(eK * np.fft.fft2(psi))
        psi = eV * psi
        psi *= absorb

D = np.array(frames_d)
P = np.array(frames_p)
# 프레임마다 다른 최댓값 → 화면 밝기 일정하게 감마 압축
Dn = (D / D.max(axis=(1, 2), keepdims=True)) ** 0.5
out = np.zeros((FRAMES, NOUT, NOUT, 2), dtype=np.uint8)
out[..., 0] = np.clip(Dn * 255, 0, 255).astype(np.uint8)
out[..., 1] = ((P + np.pi) / (2 * np.pi) * 255).astype(np.uint8)
out.tofile("public/data/wave.bin")
# 마지막 프레임의 각도 분포 (측정 = 붕괴 시 방향 뽑기용)
s = np.linspace(-1, 1, NOUT)
SX, SY = np.meshgrid(s, s, indexing="ij")
ang = np.arctan2(SY, SX)
hist, _ = np.histogram(ang, bins=72, range=(-np.pi, np.pi), weights=D[-1])
json.dump({"frames": FRAMES, "n": NOUT, "halfWidth": Lbox / 4, "k0": k0, "dt": dt * steps_per_frame,
           "norm": norms, "angular": (hist / hist.sum()).round(5).tolist()},
          open("public/data/wave.json", "w"))
print("frames", FRAMES, "norm 처음/끝 %.3f/%.3f" % (norms[0], norms[-1]), "bytes", out.nbytes)
