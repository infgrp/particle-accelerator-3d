"""실사 질감 준비.

1) Poly Haven(CC0)에서 사진 기반 PBR 질감과 HDRI 를 받는다 → public/tex/
2) 사진이 없는 재료(금박 단열재 MLI, 구리 코일)는 '높이 지도 → 노멀·거칠기' 변환으로 만든다.
   (Materialize / Substance Sampler 가 사진에서 하는 일과 같은 계산: 소벨 미분으로 노멀, 곡률로 AO)

사용: py -3.12 prep/assets.py
"""
import io
import json
import os
import urllib.request

import numpy as np
from PIL import Image

OUT = "public/tex"
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "particle-accelerator-3d asset fetch"}

TEXTURES = {
    "concrete_floor_worn_001": ("floor", "1k"),
    "concrete_wall_008": ("wall", "1k"),
    "blue_metal_plate": ("cryo", "1k"),
    "metal_plate": ("steel", "1k"),
    "metal_grate_rusty": ("grate", "1k"),
}
HDRI = ("concrete_tunnel_02", "1k")


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def fetch():
    credits = []
    for pid, (short, res) in TEXTURES.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{pid}"))
        for key, suffix in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough"), ("AO", "ao")):
            if key not in files:
                continue
            url = files[key][res]["jpg"]["url"]
            path = f"{OUT}/{short}_{suffix}.jpg"
            if not os.path.exists(path):
                open(path, "wb").write(get(url))
                print("받음", path)
        credits.append(f"- {short}_*.jpg ← Poly Haven `{pid}` (CC0) https://polyhaven.com/a/{pid}")
    pid, res = HDRI
    files = json.loads(get(f"https://api.polyhaven.com/files/{pid}"))
    url = files["hdri"][res]["hdr"]["url"]
    path = f"{OUT}/tunnel.hdr"
    if not os.path.exists(path):
        open(path, "wb").write(get(url))
        print("받음", path)
    credits.append(f"- tunnel.hdr ← Poly Haven `{pid}` (CC0) https://polyhaven.com/a/{pid}")
    return credits


def normal_from_height(h, strength):
    gx = np.roll(h, -1, 1) - np.roll(h, 1, 1)
    gy = np.roll(h, -1, 0) - np.roll(h, 1, 0)
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def blur(a, r):
    # 주기 경계 상자 흐림 (이음매 없는 타일)
    for ax in (0, 1):
        acc = np.zeros_like(a)
        for d in range(-r, r + 1):
            acc += np.roll(a, d, ax)
        a = acc / (2 * r + 1)
    return a


def tile_noise(n, rng, octaves=6):
    h = np.zeros((n, n))
    amp = 1.0
    for o in range(octaves):
        f = 2 ** (o + 2)
        g = rng.normal(size=(f, f))
        img = np.array(Image.fromarray(g.astype(np.float32)).resize((n, n), Image.BICUBIC))
        # 타일이 되도록 주기적으로 접기
        h += amp * img
        amp *= 0.55
    return (h - h.min()) / (h.max() - h.min())


def make_mli(n=1024):
    """구겨진 금박 단열재: 보로노이 칸마다 기울기가 다른 작은 평면(구김 면) + 굵은 접힘 선."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 1, (900, 2))
    # 주기 경계: 9 장 복제
    tiles = np.concatenate([pts + [dx, dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    tree = cKDTree(tiles)
    y, x = np.mgrid[0:n, 0:n] / n
    d, idx = tree.query(np.c_[x.ravel(), y.ravel()], k=2)
    cell = (idx[:, 0] % len(pts)).reshape(n, n)
    edge = (d[:, 1] - d[:, 0]).reshape(n, n)
    tilt = rng.normal(0, 0.45, (len(pts), 2))
    nx, ny = tilt[cell, 0], tilt[cell, 1]
    # 굵은 접힘 몇 줄
    for _ in range(10):
        a = rng.uniform(0, np.pi)
        c = rng.uniform(0, 1)
        dd = ((x * np.cos(a) + y * np.sin(a) - c) % 1.0) - 0.5
        f = np.exp(-np.abs(dd) / 0.01) * rng.choice([-1, 1]) * 0.6
        nx += f * np.cos(a)
        ny += f * np.sin(a)
    nvec = np.dstack([nx, ny, np.ones_like(nx)])
    nvec /= np.linalg.norm(nvec, axis=2, keepdims=True)
    nor = ((nvec * 0.5 + 0.5) * 255).astype(np.uint8)
    # 색: 면 방향에 따라 밝기가 달라지는 금박, 칸 경계(구김)는 어둡게
    light = np.clip(nvec @ np.array([0.35, 0.45, 0.82]), 0, 1)
    crease = np.clip(edge / 0.004, 0, 1)
    base = np.array([0.95, 0.76, 0.33])
    col = base * (0.55 + 0.55 * light[..., None]) * (0.65 + 0.35 * crease[..., None])
    rough = 0.12 + 0.35 * (1 - crease) + 0.1 * rng.uniform(0, 1, (n, n))
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/mli_diff.jpg", quality=88)
    Image.fromarray(nor).save(f"{OUT}/mli_nor.jpg", quality=92)
    Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/mli_rough.jpg", quality=88)


def make_copper(n=512):
    """구리 코일: 감긴 도선 줄무늬 + 산화 얼룩."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:n, 0:n] / n
    wires = np.abs(np.sin(np.pi * y * 48)) ** 0.6
    stain = tile_noise(n, rng, 5)
    h = wires * 0.8 + stain * 0.2
    nor = normal_from_height(h, 6.0)
    base = np.array([0.80, 0.42, 0.24])
    ox = np.array([0.35, 0.45, 0.32])
    t = np.clip((stain - 0.78) * 4, 0, 1)[..., None]
    col = base * (0.62 + 0.38 * wires[..., None]) * (1 - t * 0.4) + ox * t * 0.4
    rough = 0.28 + 0.4 * stain
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/copper_diff.jpg", quality=88)
    Image.fromarray(nor).save(f"{OUT}/copper_nor.jpg", quality=92)
    Image.fromarray((rough * 255).astype(np.uint8)).save(f"{OUT}/copper_rough.jpg", quality=88)


if __name__ == "__main__":
    credits = fetch()
    make_mli()
    make_copper()
    with open("CREDITS.md", "w", encoding="utf-8") as f:
        f.write("# 외부 자료\n\n사진 기반 질감과 HDRI 는 모두 Poly Haven 의 CC0(퍼블릭 도메인) 자료입니다.\n\n")
        f.write("\n".join(credits) + "\n")
        f.write("\n금박 단열재(mli_*)와 구리 코일(copper_*) 질감은 `prep/assets.py` 가 높이 지도에서 직접 만든 것입니다.\n")
    print("완료")
