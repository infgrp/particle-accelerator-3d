// 안개상자(거품상자) 사진: 충돌에서 나온 입자를 자기장이 사진 면에 수직인 상자 속에서 다시 추적한다.
// 액체 수소의 이온화 손실(최소 0.028 GeV/m, 1/β² 로 커짐)과 다중 산란(X₀ = 8.9 m)을 넣어
// 느린 입자는 나선으로 감겨들고, 무거운 느린 입자는 굵은 비적을 남긴다.
// 덧붙인 현상: δ선(튕겨 나온 전자의 작은 소용돌이), 광자 → 전자쌍(V), π·K 붕괴 꺾임, 핵 충돌 별 모양.
import type { EventRecord } from "../app/engine";

export type ChamberView = "side" | "end";

const B = 3.0; // T
const CQ = 0.299792458;
const K0 = 0.028; // GeV/m (액체 수소 최소 이온화)
const X0 = 8.9; // m (액체 수소 복사 길이)
const LAMBDA_I = 7.3; // m (핵 충돌 길이)
const CONV = 1.0; // m — 광자가 전자쌍으로 바뀌는 평균 거리 (변환판, 보기 좋게 줄임)
const ME = 0.000511;
const W = 960,
  H = 600;
const HALF_A = 1.5; // m (사진 가로 반폭)
const PXM = W / (2 * HALF_A); // px/m
const HALF_B = H / 2 / PXM;
const HALF_C = 0.5; // m (상자 깊이 반쪽 — 사진 면에 수직)
const VIS = 2.6; // 화면에서 비적이 자라는 속도 [m/s]

interface Trk {
  a: number;
  b: number;
  c: number;
  da: number;
  db: number;
  dc: number;
  p: number;
  m: number;
  q: number;
  t0: number;
  pdg: number;
  maxPath: number;
  depth: number;
  label?: string;
}

const NAMES: Record<number, string> = {
  11: "e⁻",
  [-11]: "e⁺",
  13: "μ⁻",
  [-13]: "μ⁺",
  211: "π⁺",
  [-211]: "π⁻",
  321: "K⁺",
  [-321]: "K⁻",
  2212: "p",
  [-2212]: "p̄",
};

function gauss() {
  let u = 0;
  while (u === 0) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

/** 단위 벡터 d 를 각 θ 만큼, 무작위 방위로 기울인다 */
function tilt(d: [number, number, number], th: number): [number, number, number] {
  const [x, y, z] = d;
  // d 에 수직인 두 벡터
  let ux = -y,
    uy = x,
    uz = 0;
  if (Math.abs(z) > 0.9) {
    ux = 0;
    uy = -z;
    uz = y;
  }
  const ul = Math.hypot(ux, uy, uz) || 1;
  ux /= ul;
  uy /= ul;
  uz /= ul;
  const vx = y * uz - z * uy,
    vy = z * ux - x * uz,
    vz = x * uy - y * ux;
  const ph = Math.random() * 2 * Math.PI;
  const s = Math.sin(th),
    c = Math.cos(th);
  const cx = Math.cos(ph) * s,
    cy = Math.sin(ph) * s;
  const r: [number, number, number] = [x * c + ux * cx + vx * cy, y * c + uy * cx + vy * cy, z * c + uz * cx + vz * cy];
  const l = Math.hypot(...r);
  return [r[0] / l, r[1] / l, r[2] / l];
}

export class CloudChamber {
  private ctx: CanvasRenderingContext2D;
  private bg: HTMLCanvasElement;
  private grain: HTMLCanvasElement;
  private layer: HTMLCanvasElement;
  private lctx: CanvasRenderingContext2D;
  private acc = new Float32Array(W * H);
  private img: ImageData;
  private drops = new Float32Array(0); // x, y, w, t
  private nDrops = 0;
  private next = 0;
  private t = 0;
  private dirty = false;
  private labelsAt: { x: number; y: number; text: string; t: number; col: string }[] = [];
  view: ChamberView = "side";
  showLabels = true;
  rec: EventRecord | null = null;
  stats = { tracks: 0, deltas: 0, pairs: 0, kinks: 0, stars: 0 };

  constructor(private canvas: HTMLCanvasElement) {
    canvas.width = W;
    canvas.height = H;
    this.ctx = canvas.getContext("2d")!;
    this.layer = document.createElement("canvas");
    this.layer.width = W;
    this.layer.height = H;
    this.lctx = this.layer.getContext("2d")!;
    this.img = this.lctx.createImageData(W, H);
    this.bg = this.makeBackground();
    this.grain = this.makeGrain();
  }

  private makeBackground() {
    const c = document.createElement("canvas");
    c.width = W;
    c.height = H;
    const g = c.getContext("2d")!;
    const rg = g.createRadialGradient(W * 0.48, H * 0.5, 30, W / 2, H / 2, W * 0.62);
    rg.addColorStop(0, "#1c1f24");
    rg.addColorStop(0.6, "#101215");
    rg.addColorStop(1, "#030304");
    g.fillStyle = rg;
    g.fillRect(0, 0, W, H);
    // 옅은 안개 덩어리
    g.globalCompositeOperation = "lighter";
    for (let i = 0; i < 70; i++) {
      const x = Math.random() * W,
        y = Math.random() * H,
        r = 40 + Math.random() * 160;
      const mg = g.createRadialGradient(x, y, 0, x, y, r);
      mg.addColorStop(0, `rgba(150,160,170,${0.012 + Math.random() * 0.018})`);
      mg.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = mg;
      g.fillRect(x - r, y - r, 2 * r, 2 * r);
    }
    g.globalCompositeOperation = "source-over";
    // 기준 십자 표시 (상자 창에 새긴 눈금)
    g.strokeStyle = "rgba(210,215,220,0.22)";
    g.lineWidth = 1;
    for (let i = 1; i < 6; i++)
      for (let j = 1; j < 4; j++) {
        const x = (i * W) / 6,
          y = (j * H) / 4;
        g.beginPath();
        g.moveTo(x - 5, y);
        g.lineTo(x + 5, y);
        g.moveTo(x, y - 5);
        g.lineTo(x, y + 5);
        g.stroke();
      }
    return c;
  }

  private makeGrain() {
    const c = document.createElement("canvas");
    c.width = W + 64;
    c.height = H + 64;
    const g = c.getContext("2d")!;
    const im = g.createImageData(c.width, c.height);
    for (let i = 0; i < im.data.length; i += 4) {
      const v = Math.random() * 255;
      im.data[i] = im.data[i + 1] = im.data[i + 2] = v;
      im.data[i + 3] = 255;
    }
    g.putImageData(im, 0, 0);
    return c;
  }

  /** 사건 하나를 상자 속에서 추적해 물방울 목록을 만든다 */
  show(rec: EventRecord | null) {
    this.rec = rec;
    this.acc.fill(0);
    this.nDrops = 0;
    this.next = 0;
    this.t = 0;
    this.labelsAt = [];
    this.stats = { tracks: 0, deltas: 0, pairs: 0, kinks: 0, stars: 0 };
    this.drops = new Float32Array(400000 * 4);
    if (!rec) return this.rebuild();
    const side = this.view === "side";
    // 화면 좌표 (x 빔, y 위, z 가로) → 사진 (a 가로, b 세로, c 깊이 = 자기장 방향)
    const toABC = (v: [number, number, number]): [number, number, number] => (side ? [v[0], v[1], v[2]] : [v[2], v[1], v[0]]);
    const stack: Trk[] = [];
    const beamM = rec.machine === "lep" ? ME : 0.938;
    const beamP = Math.max(5, rec.rs / 2);
    if (side) {
      // 지나가는 빔 입자 몇 개 + 충돌한 두 입자 (왼쪽·오른쪽에서 꼭짓점까지)
      for (let i = 0; i < 6; i++) {
        const fromLeft = i % 2 === 0;
        stack.push({ a: fromLeft ? -HALF_A : HALF_A, b: gauss() * 0.28, c: 0, da: fromLeft ? 1 : -1, db: 0, dc: 0, p: beamP, m: beamM, q: fromLeft ? 1 : -1, t0: 0, pdg: 0, maxPath: 2 * HALF_A, depth: 0 });
      }
      stack.push({ a: -HALF_A, b: 0, c: 0, da: 1, db: 0, dc: 0, p: beamP, m: beamM, q: 1, t0: 0, pdg: 0, maxPath: HALF_A, depth: 0 });
      stack.push({ a: HALF_A, b: 0, c: 0, da: -1, db: 0, dc: 0, p: beamP, m: beamM, q: -1, t0: 0, pdg: 0, maxPath: HALF_A, depth: 0 });
    }
    const tv = side ? HALF_A / VIS : 0; // 꼭짓점에 닿는 시각
    // 최종 입자: 경입자·광자·센 입자부터 이름표
    const parts = [...rec.parts].sort((x, y) => Math.hypot(...y.p) - Math.hypot(...x.p));
    let nLab = 0,
      nGam = 0;
    for (const q of parts) {
      const pm = Math.hypot(...q.p);
      if (pm < 0.02) continue;
      const d = toABC(q.p).map((v) => v / pm) as [number, number, number];
      const lep = q.kind === "e" || q.kind === "mu";
      const wantLabel = nLab < 7 && (lep ? pm > 1 : q.kind === "gamma" ? pm > 3 && nGam++ < 2 : pm > 4) && q.kind !== "nu" && q.kind !== "nhad";
      let label: string | undefined;
      if (wantLabel) {
        label = q.kind === "gamma" ? "γ → e⁺e⁻" : NAMES[q.pdg] ?? "";
        if (label) nLab++;
        else label = undefined;
      }
      stack.push({ a: 0, b: 0, c: 0, da: d[0], db: d[1], dc: d[2], p: pm, m: q.m, q: q.q, t0: tv, pdg: q.pdg, maxPath: 50, depth: 0, label });
    }
    let guard = 0;
    while (stack.length && guard++ < 4000) this.track(stack.pop()!, stack);
    // 물방울을 나타나는 시각 순서로
    const n = this.nDrops;
    const idx = new Uint32Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    idx.sort((x, y) => this.drops[x * 4 + 3] - this.drops[y * 4 + 3]);
    const sorted = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) sorted.set(this.drops.subarray(idx[i] * 4, idx[i] * 4 + 4), i * 4);
    this.drops = sorted;
    this.declutter();
    this.rebuild();
  }

  /** 대전 입자 하나 (중성은 보이지 않게 날아가 변환·붕괴만) */
  private track(k: Trk, stack: Trk[]) {
    const lightKinds = new Set([22]);
    let { a, b, c, da, db, dc, p } = k;
    const m = k.m,
      q = k.q;
    let s = 0;
    const isPhoton = lightKinds.has(k.pdg);
    if (isPhoton) {
      // 보이지 않다가 전자쌍으로
      const L = -Math.log(Math.random() + 1e-9) * CONV;
      const ax = a + da * L,
        bx = b + db * L;
      if (Math.abs(ax) > HALF_A || Math.abs(bx) > HALF_B || p < 0.004) return;
      const x = 0.1 + 0.8 * Math.random();
      const th = Math.min(0.3, ME / Math.max(p, 1e-3));
      for (const [sgn, f] of [
        [-1, x],
        [1, 1 - x],
      ]) {
        const nd = tilt([da, db, dc], th);
        stack.push({ a: ax, b: bx, c: c + dc * L, da: nd[0], db: nd[1], dc: nd[2], p: p * f, m: ME, q: sgn, t0: k.t0 + L / VIS, pdg: sgn < 0 ? 11 : -11, maxPath: 30, depth: k.depth + 1 });
      }
      this.stats.pairs++;
      if (k.label) this.labelsAt.push({ ...this.px(ax, bx), text: k.label, t: k.t0 + L / VIS, col: "#ffe08a" });
      return;
    }
    if (q === 0) return; // 중성자·중성미자: 흔적 없음
    this.stats.tracks++;
    const hadron = Math.abs(k.pdg) === 211 || Math.abs(k.pdg) === 321 || Math.abs(k.pdg) === 2212;
    const ctau = Math.abs(k.pdg) === 211 ? 7.8 : Math.abs(k.pdg) === 321 ? 3.71 : 0;
    let steps = 0;
    let labelDone = !k.label;
    while (steps++ < 9000) {
      const E = Math.sqrt(p * p + m * m);
      const beta = p / E;
      const pPlane = p * Math.hypot(da, db);
      const R = pPlane / (CQ * B);
      const dl = Math.min(0.01, Math.max(0.0012, R / 12));
      // 이온화 손실 (1/β², 아주 느리면 상한)
      const dedx = K0 * Math.min(1 / (beta * beta), 40);
      const E2 = E - dedx * dl;
      if (E2 <= m * 1.0004 || E2 - m < 0.0015) break;
      p = Math.sqrt(E2 * E2 - m * m);
      // 자기장(깊이 방향 c) 둘레로 회전
      const w = (-q * CQ * B * dl) / p;
      const cw = Math.cos(w),
        sw = Math.sin(w);
      const na = da * cw - db * sw,
        nb = da * sw + db * cw;
      da = na;
      db = nb;
      // 다중 산란
      const th0 = (0.0136 / (beta * p)) * Math.sqrt(dl / X0);
      if (th0 > 1e-5) {
        const r = tilt([da, db, dc], Math.abs(gauss()) * th0);
        da = r[0];
        db = r[1];
        dc = r[2];
      }
      const pa = a,
        pb = b;
      a += da * dl;
      b += db * dl;
      c += dc * dl;
      s += dl;
      if (Math.abs(a) > HALF_A || Math.abs(b) > HALF_B || Math.abs(c) > HALF_C || s > k.maxPath) break;
      const t = k.t0 + s / VIS;
      // 물방울: 이온화가 셀수록 촘촘
      const dens = 520 * Math.min(dedx / K0, 9);
      const nd = dens * dl;
      let cnt = Math.floor(nd) + (Math.random() < nd - Math.floor(nd) ? 1 : 0);
      const thick = Math.min(dedx / K0, 9);
      while (cnt-- > 0 && this.nDrops < this.drops.length / 4) {
        const f = Math.random();
        const x = (pa + (a - pa) * f) * PXM + W / 2;
        const y = H / 2 - (pb + (b - pb) * f) * PXM;
        const j = gauss() * (0.45 + 0.12 * thick);
        const o = this.nDrops * 4;
        this.drops[o] = x - db * j;
        this.drops[o + 1] = y - da * j;
        this.drops[o + 2] = 0.55 + 0.25 * Math.random() + 0.06 * thick;
        this.drops[o + 3] = t;
        this.nDrops++;
      }
      if (!labelDone && s > 0.75) {
        this.labelsAt.push({ ...this.px(a, b), text: k.label!, t, col: this.labCol(k.pdg) });
        labelDone = true;
      }
      // δ선: 튕겨 나온 전자 (T 2–30 MeV, dN/dT ∝ 1/T²)
      if (k.pdg !== 11 && k.pdg !== -11 && k.depth < 2) {
        const rate = 0.6 / (beta * beta);
        if (Math.random() < rate * dl) {
          const T = 1 / (1 / 0.002 - Math.random() * (1 / 0.002 - 1 / 0.03));
          const pe = Math.sqrt(T * T + 2 * T * ME);
          const th = Math.acos(Math.min(1, T / pe));
          const nd2 = tilt([da, db, dc], th);
          stack.push({ a, b, c, da: nd2[0], db: nd2[1], dc: nd2[2], p: pe, m: ME, q: -1, t0: t, pdg: 11, maxPath: 5, depth: k.depth + 1 });
          this.stats.deltas++;
        }
      }
      // 붕괴 꺾임 (π, K → μ ν)
      if (ctau > 0 && Math.random() < dl / ((p / m) * ctau)) {
        const pd = Math.abs(k.pdg) === 321 ? 0.236 : 0.03;
        const nd2 = tilt([da, db, dc], Math.min(1.2, pd / p) * (0.5 + Math.random() * 0.5));
        stack.push({ a, b, c, da: nd2[0], db: nd2[1], dc: nd2[2], p: p * (Math.abs(k.pdg) === 321 ? 0.75 : 0.85), m: 0.10566, q, t0: t, pdg: q > 0 ? -13 : 13, maxPath: 50, depth: k.depth + 1 });
        this.stats.kinks++;
        return;
      }
      // 핵 충돌 → 별 모양
      if (hadron && k.depth < 2 && Math.random() < dl / LAMBDA_I) {
        const n = 2 + Math.floor(Math.random() * 3);
        for (let i = 0; i < n; i++) {
          const proton = i === 0 && Math.random() < 0.6;
          const pp = proton ? 0.2 + Math.random() * 0.35 : 0.08 + Math.random() * Math.min(0.6, p * 0.3);
          const nd2 = tilt([da, db, dc], Math.acos(Math.random() * 2 - 1) * 0.8);
          stack.push({ a, b, c, da: nd2[0], db: nd2[1], dc: nd2[2], p: pp, m: proton ? 0.938 : 0.1396, q: proton ? 1 : i % 2 ? -1 : 1, t0: t, pdg: proton ? 2212 : i % 2 ? -211 : 211, maxPath: 30, depth: k.depth + 1 });
        }
        this.stats.stars++;
        return;
      }
    }
    if (!labelDone && s > 0.12) this.labelsAt.push({ ...this.px(a, b), text: k.label!, t: k.t0 + s / VIS, col: this.labCol(k.pdg) });
  }

  private labCol(pdg: number) {
    const a = Math.abs(pdg);
    return a === 13 ? "#ff8a8a" : a === 11 ? "#8affb4" : "#cfe3ff";
  }

  /** 이름표가 서로 겹치면 아래로 밀고, 그래도 겹치면 뺀다 */
  private declutter() {
    const g = this.ctx;
    g.font = "600 17px 'Pretendard','Noto Sans KR',sans-serif";
    const boxes: [number, number, number, number][] = [];
    const keep: typeof this.labelsAt = [];
    const hit = (x: number, y: number, w: number) => boxes.some(([bx, by, bw, bh]) => x < bx + bw && x + w > bx && y < by + bh && y + 22 > by);
    for (const l of this.labelsAt) {
      const w = g.measureText(l.text).width + 10;
      l.x = Math.min(Math.max(l.x, 4), W - w - 14);
      l.y = Math.min(Math.max(l.y, 24), H - 50);
      let ok = false;
      for (const dy of [0, 24, -24, 48, -48]) {
        if (!hit(l.x + 6, l.y - 18 + dy, w)) {
          l.y += dy;
          ok = true;
          break;
        }
      }
      if (!ok) continue;
      boxes.push([l.x + 6, l.y - 18, w, 22]);
      keep.push(l);
    }
    this.labelsAt = keep;
  }

  private px(a: number, b: number) {
    return { x: a * PXM + W / 2, y: H / 2 - b * PXM };
  }

  setView(v: ChamberView) {
    if (v === this.view) return;
    this.view = v;
    this.show(this.rec);
  }

  private rebuild() {
    this.dirty = true;
  }

  /** 시간 진행: 새로 맺힌 물방울을 쌓고 사진을 다시 그린다 */
  frame(dt: number) {
    this.t += dt;
    const d = this.drops;
    let added = false;
    while (this.next < this.nDrops && d[this.next * 4 + 3] <= this.t) {
      const o = this.next * 4;
      this.splat(d[o], d[o + 1], d[o + 2]);
      this.next++;
      added = true;
    }
    if (added || this.dirty) {
      this.dirty = false;
      const px = this.img.data;
      const acc = this.acc;
      for (let i = 0, j = 0; i < acc.length; i++, j += 4) {
        const v = acc[i];
        if (v <= 0.002) {
          px[j + 3] = 0;
          continue;
        }
        const e = 1 - Math.exp(-v * 1.6);
        px[j] = 255 * e;
        px[j + 1] = 248 * e;
        px[j + 2] = 232 * e;
        px[j + 3] = 255 * e;
      }
      this.lctx.putImageData(this.img, 0, 0);
    }
    this.draw();
  }

  private splat(x: number, y: number, w: number) {
    const xi = Math.round(x),
      yi = Math.round(y);
    if (xi < 1 || yi < 1 || xi >= W - 1 || yi >= H - 1) return;
    const a = this.acc;
    const k = yi * W + xi;
    a[k] += w;
    const s = w * 0.32;
    a[k - 1] += s;
    a[k + 1] += s;
    a[k - W] += s;
    a[k + W] += s;
    const s2 = w * 0.12;
    a[k - W - 1] += s2;
    a[k - W + 1] += s2;
    a[k + W - 1] += s2;
    a[k + W + 1] += s2;
  }

  private draw() {
    const g = this.ctx;
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
    g.filter = "none";
    g.drawImage(this.bg, 0, 0);
    // 물방울이 퍼지며 번진다
    const blur = Math.min(1.1, Math.max(0, this.t - 3) * 0.12);
    g.filter = blur > 0.05 ? `blur(${blur.toFixed(2)}px)` : "none";
    g.globalCompositeOperation = "lighter";
    g.drawImage(this.layer, 0, 0);
    g.filter = "blur(3px)";
    g.globalAlpha = 0.35;
    g.drawImage(this.layer, 0, 0);
    g.filter = "none";
    // 필름 입자
    g.globalAlpha = 0.045;
    g.drawImage(this.grain, -Math.random() * 64, -Math.random() * 64);
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
    // 가장자리 어둡게
    const vg = g.createRadialGradient(W / 2, H / 2, H * 0.35, W / 2, H / 2, W * 0.62);
    vg.addColorStop(0, "rgba(0,0,0,0)");
    vg.addColorStop(1, "rgba(0,0,0,0.55)");
    g.fillStyle = vg;
    g.fillRect(0, 0, W, H);
    // 이름표
    g.font = "600 17px 'Pretendard','Noto Sans KR',sans-serif";
    if (this.showLabels)
      for (const l of this.labelsAt) {
        if (l.t > this.t) continue;
        g.fillStyle = "rgba(0,0,0,0.55)";
        const tw = g.measureText(l.text).width;
        g.fillRect(l.x + 6, l.y - 18, tw + 8, 22);
        g.fillStyle = l.col;
        g.fillText(l.text, l.x + 10, l.y - 1);
      }
    // 축척과 자기장
    g.fillStyle = "rgba(235,235,230,0.85)";
    g.strokeStyle = "rgba(235,235,230,0.85)";
    g.lineWidth = 2;
    const x0 = W - 30 - 0.5 * PXM,
      y0 = H - 26;
    g.beginPath();
    g.moveTo(x0, y0);
    g.lineTo(x0 + 0.5 * PXM, y0);
    g.moveTo(x0, y0 - 5);
    g.lineTo(x0, y0 + 5);
    g.moveTo(x0 + 0.5 * PXM, y0 - 5);
    g.lineTo(x0 + 0.5 * PXM, y0 + 5);
    g.stroke();
    g.font = "15px 'Pretendard','Noto Sans KR',sans-serif";
    g.fillText("50 cm", x0 + 0.25 * PXM - 18, y0 - 9);
    // B ⊙
    g.beginPath();
    g.arc(34, H - 30, 10, 0, Math.PI * 2);
    g.stroke();
    g.beginPath();
    g.arc(34, H - 30, 2.6, 0, Math.PI * 2);
    g.fill();
    g.fillText(`B = ${B.toFixed(1)} T (사진 면에서 나오는 쪽)`, 52, H - 25);
    if (this.rec?.invisible) {
      g.font = "600 20px 'Pretendard','Noto Sans KR',sans-serif";
      g.fillStyle = "rgba(255,180,220,0.9)";
      g.fillText("Z → ν ν̄ : 두 빔이 만난 자리에서 아무것도 나오지 않는다", W / 2 - 250, H / 2 + 60);
    }
  }
}
