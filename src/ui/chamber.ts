// 거품상자 사진: 충돌에서 나온 입자를 자기장이 사진 면에 수직인 상자 속에서 다시 추적한다.
// 액체 수소의 이온화 손실(최소 0.028 GeV/m, 1/β² 로 커짐)과 다중 산란(X₀ = 8.9 m)을 넣어
// 느린 입자는 나선으로 감겨들고, 무거운 느린 입자는 굵은 비적을 남긴다.
// 덧붙인 현상: δ선(튕겨 나온 전자의 작은 소용돌이), 광자 → 전자쌍(V), π·K 붕괴 꺾임, 핵 충돌 별 모양.
// 비적은 입자 종류마다 다른 색의 가는 선으로 그린다 (내부 해상도 = 화면 크기의 2배).
import type { EventRecord } from "../app/engine";

export type ChamberView = "side" | "end";

const B = 3.0; // T
const CQ = 0.299792458;
const K0 = 0.028; // GeV/m (액체 수소 최소 이온화)
const X0 = 8.9; // m (액체 수소 복사 길이)
const LAMBDA_I = 7.3; // m (핵 충돌 길이)
const CONV = 1.0; // m — 광자가 전자쌍으로 바뀌는 평균 거리 (보기 좋게 줄임)
const ME = 0.000511;
const W = 960, // 논리 좌표 (그리기는 S 배 해상도)
  H = 600;
const S = 2;
const HALF_A = 1.5; // m (사진 가로 반폭)
const PXM = W / (2 * HALF_A); // 논리 px/m
const HALF_B = H / 2 / PXM;
const HALF_C = 0.5; // m (상자 깊이 반쪽 — 사진 면에 수직)
const VIS = 2.6; // 화면에서 비적이 자라는 속도 [m/s]
const FONT = "'Pretendard','Noto Sans KR',sans-serif";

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

/** 그릴 선 하나: 점마다 x, y, t, 굵기 */
interface Line {
  pts: number[];
  col: string;
  drawn: number; // 이미 그린 점 개수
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

/** 입자별 색 (범례와 같은 순서) */
export const COLORS: { key: string; name: string; col: string }[] = [
  { key: "e", name: "전자·양전자", col: "#46f59a" },
  { key: "mu", name: "뮤온", col: "#ff5c70" },
  { key: "pi", name: "파이온", col: "#5cb6ff" },
  { key: "K", name: "케이온", col: "#ffb347" },
  { key: "p", name: "양성자", col: "#c792ff" },
  { key: "d", name: "δ선", col: "rgba(185,255,224,0.5)" },
  { key: "beam", name: "빔", col: "#9aa6b8" },
];
const COL = Object.fromEntries(COLORS.map((c) => [c.key, c.col])) as Record<string, string>;

function colorOf(pdg: number, depth: number, isDelta: boolean) {
  const a = Math.abs(pdg);
  if (pdg === 0) return COL.beam;
  if (a === 11) return isDelta ? COL.d : COL.e;
  if (a === 13) return COL.mu;
  if (a === 321) return COL.K;
  if (a === 2212) return COL.p;
  void depth;
  return COL.pi;
}

function gauss() {
  let u = 0;
  while (u === 0) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

/** 단위 벡터 d 를 각 θ 만큼, 무작위 방위로 기울인다 */
function tilt(d: [number, number, number], th: number): [number, number, number] {
  const [x, y, z] = d;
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
  private layer: HTMLCanvasElement;
  private lctx: CanvasRenderingContext2D;
  private lines: Line[] = [];
  private t = 0;
  private tEnd = 0;
  private dirty = false;
  private labelsAt: { x: number; y: number; text: string; t: number; col: string }[] = [];
  private labelsRaw: { x: number; y: number; text: string; t: number; col: string }[] = [];
  private fs = 1; // 글자 배율 (작은 창에서 키운다)
  view: ChamberView = "side";
  private _labels = true;
  rec: EventRecord | null = null;
  stats = { tracks: 0, deltas: 0, pairs: 0, kinks: 0, stars: 0, points: 0 };

  constructor(private canvas: HTMLCanvasElement) {
    canvas.width = W * S;
    canvas.height = H * S;
    this.ctx = canvas.getContext("2d")!;
    this.layer = document.createElement("canvas");
    this.layer.width = W * S;
    this.layer.height = H * S;
    this.lctx = this.layer.getContext("2d")!;
    this.bg = this.makeBackground();
  }

  get showLabels() {
    return this._labels;
  }
  set showLabels(v: boolean) {
    this._labels = v;
    this.dirty = true;
  }

  private makeBackground() {
    const c = document.createElement("canvas");
    c.width = W * S;
    c.height = H * S;
    const g = c.getContext("2d")!;
    g.scale(S, S);
    const rg = g.createRadialGradient(W * 0.48, H * 0.5, 30, W / 2, H / 2, W * 0.62);
    rg.addColorStop(0, "#161a21");
    rg.addColorStop(0.6, "#0c0f14");
    rg.addColorStop(1, "#030305");
    g.fillStyle = rg;
    g.fillRect(0, 0, W, H);
    // 옅은 안개
    g.globalCompositeOperation = "lighter";
    for (let i = 0; i < 50; i++) {
      const x = Math.random() * W,
        y = Math.random() * H,
        r = 40 + Math.random() * 160;
      const mg = g.createRadialGradient(x, y, 0, x, y, r);
      mg.addColorStop(0, `rgba(120,140,170,${0.008 + Math.random() * 0.012})`);
      mg.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = mg;
      g.fillRect(x - r, y - r, 2 * r, 2 * r);
    }
    g.globalCompositeOperation = "source-over";
    // 기준 십자 표시 (상자 창에 새긴 눈금)
    g.strokeStyle = "rgba(210,215,220,0.2)";
    g.lineWidth = 0.6;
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
    // 고운 필름 입자 (고정)
    g.setTransform(1, 0, 0, 1, 0, 0);
    const im = g.getImageData(0, 0, c.width, c.height);
    for (let i = 0; i < im.data.length; i += 4) {
      const v = (Math.random() - 0.5) * 7;
      im.data[i] += v;
      im.data[i + 1] += v;
      im.data[i + 2] += v;
    }
    g.putImageData(im, 0, 0);
    return c;
  }

  /** 사건 하나를 상자 속에서 추적해 선 목록을 만든다 */
  show(rec: EventRecord | null) {
    this.rec = rec;
    this.lines = [];
    this.t = 0;
    this.tEnd = 0;
    this.labelsAt = [];
    this.stats = { tracks: 0, deltas: 0, pairs: 0, kinks: 0, stars: 0, points: 0 };
    this.lctx.setTransform(1, 0, 0, 1, 0, 0);
    this.lctx.clearRect(0, 0, W * S, H * S);
    this.dirty = true;
    if (!rec) return;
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
      // 생성 꼭짓점 (τ 붕괴 생성물은 τ 가 날아간 만큼 떨어진 곳)
      const v0 = toABC(q.v ?? [0, 0, 0]);
      stack.push({ a: v0[0], b: v0[1], c: v0[2], da: d[0], db: d[1], dc: d[2], p: pm, m: q.m, q: q.q, t0: tv, pdg: q.pdg, maxPath: 50, depth: 0, label });
    }
    let guard = 0;
    while (stack.length && guard++ < 4000) this.track(stack.pop()!, stack);
    // 굵은 선(느린 무거운 입자)을 나중에 그려 위에 오게
    this.labelsRaw = this.labelsAt.map((l) => ({ ...l }));
    this.declutter();
  }

  /** 대전 입자 하나 (중성은 보이지 않게 날아가 변환·붕괴만) */
  private track(k: Trk, stack: Trk[], isDelta = false) {
    let { a, b, c, da, db, dc, p } = k;
    const m = k.m,
      q = k.q;
    let s = 0;
    if (k.pdg === 22) {
      // 보이지 않다가 전자쌍으로
      const L = -Math.log(Math.random() + 1e-9) * CONV;
      const ax = a + da * L,
        bx = b + db * L,
        cx = c + dc * L;
      if (Math.abs(ax) > HALF_A || Math.abs(bx) > HALF_B || Math.abs(cx) > HALF_C || p < 0.004) return;
      const x = 0.1 + 0.8 * Math.random();
      const th = Math.min(0.3, ME / Math.max(p, 1e-3));
      for (const [sgn, f] of [
        [-1, x],
        [1, 1 - x],
      ]) {
        const nd = tilt([da, db, dc], th);
        stack.push({ a: ax, b: bx, c: cx, da: nd[0], db: nd[1], dc: nd[2], p: p * f, m: ME, q: sgn, t0: k.t0 + L / VIS, pdg: sgn < 0 ? 11 : -11, maxPath: 30, depth: k.depth + 1 });
      }
      this.stats.pairs++;
      if (k.label) this.labelsAt.push({ ...this.px(ax, bx), text: k.label, t: k.t0 + L / VIS, col: "#ffe08a" });
      return;
    }
    if (q === 0) return; // 중성자·중성미자: 흔적 없음
    this.stats.tracks++;
    const delta = isDelta || (Math.abs(k.pdg) === 11 && k.maxPath === 5);
    const line: Line = { pts: [], col: colorOf(k.pdg, k.depth, delta), drawn: 0 };
    this.lines.push(line);
    const push = (aa: number, bb: number, t: number, w: number) => {
      const x = aa * PXM + W / 2,
        y = H / 2 - bb * PXM;
      const n = line.pts.length;
      if (n && Math.hypot(x - line.pts[n - 4], y - line.pts[n - 3]) < 0.6) return;
      line.pts.push(x, y, t, w);
    };
    const hadron = Math.abs(k.pdg) === 211 || Math.abs(k.pdg) === 321 || Math.abs(k.pdg) === 2212;
    const ctau = Math.abs(k.pdg) === 211 ? 7.8 : Math.abs(k.pdg) === 321 ? 3.71 : 0;
    const baseW = k.pdg === 0 ? 0.55 : delta ? 0.45 : 0.6;
    let steps = 0;
    let labelDone = !k.label;
    let w = baseW;
    push(a, b, k.t0, w);
    const finish = () => {
      line.pts.push(a * PXM + W / 2, H / 2 - b * PXM, k.t0 + s / VIS, w);
      this.tEnd = Math.max(this.tEnd, k.t0 + s / VIS);
      this.stats.points += line.pts.length / 4;
    };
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
      const rot = (-q * CQ * B * dl) / p;
      const cw = Math.cos(rot),
        sw = Math.sin(rot);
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
      a += da * dl;
      b += db * dl;
      c += dc * dl;
      s += dl;
      if (Math.abs(a) > HALF_A || Math.abs(b) > HALF_B || Math.abs(c) > HALF_C || s > k.maxPath) break;
      const t = k.t0 + s / VIS;
      // 이온화가 셀수록 (느린 무거운 입자) 조금 굵게
      w = baseW + 0.11 * Math.min(dedx / K0 - 1, 9);
      push(a, b, t, w);
      if (!labelDone && s > 0.75) {
        this.labelsAt.push({ ...this.px(a, b), text: k.label!, t, col: line.col });
        labelDone = true;
      }
      // δ선: 튕겨 나온 전자 (T 2–30 MeV, dN/dT ∝ 1/T²)
      if (Math.abs(k.pdg) !== 11 && k.depth < 2) {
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
        return finish();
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
        return finish();
      }
    }
    if (!labelDone && s > 0.12) this.labelsAt.push({ ...this.px(a, b), text: k.label!, t: k.t0 + s / VIS, col: line.col });
    finish();
  }

  /** 이름표가 서로 겹치면 아래로 밀고, 그래도 겹치면 뺀다 */
  private declutter() {
    const g = this.ctx;
    const f = this.fs;
    const lh = 20 * f;
    g.font = `600 ${15 * f}px ${FONT}`;
    const boxes: [number, number, number, number][] = [];
    const keep: typeof this.labelsAt = [];
    const hit = (x: number, y: number, w: number) => boxes.some(([bx, by, bw, bh]) => x < bx + bw && x + w > bx && y < by + bh && y + lh > by);
    for (const l0 of this.labelsRaw) {
      const l = { ...l0 };
      const w = g.measureText(l.text).width + 10 * f;
      l.x = Math.min(Math.max(l.x, 4), W - w - 14);
      l.y = Math.min(Math.max(l.y, 10 + lh), H - 30 - 2 * lh);
      let ok = false;
      for (const k of [0, 1.1, -1.1, 2.2, -2.2]) {
        if (!hit(l.x + 6, l.y - 0.8 * lh + k * lh, w)) {
          l.y += k * lh;
          ok = true;
          break;
        }
      }
      if (!ok) continue;
      boxes.push([l.x + 6, l.y - 0.8 * lh, w, lh]);
      keep.push(l);
    }
    this.labelsAt = keep;
  }

  /** 화면에 보이는 크기에 맞춘 글자 배율 */
  private fitFont() {
    const cw = this.canvas.clientWidth || W;
    const f = Math.round(Math.min(2.4, Math.max(1, (W / cw) * 0.95)) * 10) / 10;
    if (f !== this.fs) {
      this.fs = f;
      this.declutter();
      this.dirty = true;
    }
  }

  private px(a: number, b: number) {
    return { x: a * PXM + W / 2, y: H / 2 - b * PXM };
  }

  setView(v: ChamberView) {
    if (v === this.view) return;
    this.view = v;
    this.show(this.rec);
  }

  /** 시간 진행: 새로 자란 선 조각을 쌓고 사진을 다시 그린다 */
  frame(dt: number) {
    const before = this.t;
    this.t += dt;
    this.fitFont();
    let added = false;
    const g = this.lctx;
    g.setTransform(S, 0, 0, S, 0, 0);
    g.lineCap = "round";
    g.lineJoin = "round";
    for (const L of this.lines) {
      const P = L.pts;
      const n = P.length / 4;
      if (L.drawn >= n) continue;
      if (P[2] > this.t) continue;
      let i = Math.max(1, L.drawn);
      if (L.drawn === 0) L.drawn = 1;
      g.strokeStyle = L.col;
      // 같은 굵기끼리 묶어 긋는다
      while (i < n && P[i * 4 + 2] <= this.t) {
        const w = Math.round(P[i * 4 + 3] * 10) / 10;
        g.lineWidth = w;
        g.beginPath();
        g.moveTo(P[(i - 1) * 4], P[(i - 1) * 4 + 1]);
        while (i < n && P[i * 4 + 2] <= this.t && Math.round(P[i * 4 + 3] * 10) / 10 === w) {
          g.lineTo(P[i * 4], P[i * 4 + 1]);
          i++;
        }
        g.stroke();
        added = true;
      }
      L.drawn = i;
    }
    const labelPassed = this.labelsAt.some((l) => l.t > before && l.t <= this.t);
    if (added || labelPassed || this.dirty) {
      this.dirty = false;
      this.draw();
    }
  }

  private draw() {
    const g = this.ctx;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
    g.filter = "none";
    g.drawImage(this.bg, 0, 0);
    // 은은한 빛 번짐 + 또렷한 선
    g.globalCompositeOperation = "lighter";
    g.filter = `blur(${2.5 * S}px)`;
    g.globalAlpha = 0.55;
    g.drawImage(this.layer, 0, 0);
    g.filter = "none";
    g.globalAlpha = 1;
    g.drawImage(this.layer, 0, 0);
    g.globalCompositeOperation = "source-over";
    g.setTransform(S, 0, 0, S, 0, 0);
    // 가장자리 어둡게
    const vg = g.createRadialGradient(W / 2, H / 2, H * 0.4, W / 2, H / 2, W * 0.64);
    vg.addColorStop(0, "rgba(0,0,0,0)");
    vg.addColorStop(1, "rgba(0,0,0,0.45)");
    g.fillStyle = vg;
    g.fillRect(0, 0, W, H);
    // 이름표
    const f = this.fs;
    g.font = `600 ${15 * f}px ${FONT}`;
    if (this._labels)
      for (const l of this.labelsAt) {
        if (l.t > this.t) continue;
        const tw = g.measureText(l.text).width;
        g.fillStyle = "rgba(0,0,0,0.6)";
        g.fillRect(l.x + 6, l.y - 16 * f, tw + 8 * f, 20 * f);
        g.fillStyle = l.col;
        g.fillText(l.text, l.x + 6 + 4 * f, l.y - 1 * f);
      }
    // 축척과 자기장
    g.fillStyle = "rgba(235,235,230,0.85)";
    g.strokeStyle = "rgba(235,235,230,0.85)";
    g.lineWidth = 1.2;
    const x0 = W - 30 - 0.5 * PXM,
      y0 = H - 24;
    g.beginPath();
    g.moveTo(x0, y0);
    g.lineTo(x0 + 0.5 * PXM, y0);
    g.moveTo(x0, y0 - 5);
    g.lineTo(x0, y0 + 5);
    g.moveTo(x0 + 0.5 * PXM, y0 - 5);
    g.lineTo(x0 + 0.5 * PXM, y0 + 5);
    g.stroke();
    g.font = `${14 * f}px ${FONT}`;
    g.textAlign = "center";
    g.fillText("50 cm", x0 + 0.25 * PXM, y0 - 8);
    g.textAlign = "left";
    const r = 9 * Math.min(f, 1.6);
    g.beginPath();
    g.arc(16 + r, H - 14 - r, r, 0, Math.PI * 2);
    g.stroke();
    g.beginPath();
    g.arc(16 + r, H - 14 - r, r * 0.27, 0, Math.PI * 2);
    g.fill();
    g.fillText(f > 1.5 ? `B = ${B.toFixed(1)} T` : `B = ${B.toFixed(1)} T (사진 면에서 나오는 쪽)`, 24 + 2 * r, H - 14 - r + 5 * f);
    if (this.rec?.invisible) {
      g.font = `600 19px ${FONT}`;
      g.fillStyle = "rgba(255,180,220,0.9)";
      g.textAlign = "center";
      g.fillText("Z → ν ν̄ : 두 빔이 만난 자리에서 아무것도 나오지 않는다", W / 2, H / 2 + 60);
      g.textAlign = "left";
    }
  }
}
