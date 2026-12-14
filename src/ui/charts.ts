// D3 그래프: 램프 기록 · 불변 질량 · Z 공명선 · η–φ 열량계 지도 · 파인먼 그림 · 양자 도약(QuTiP)
import * as d3 from "d3";
import type { Stats } from "../sim/accelerator";
import type { DecayInfo } from "../scene/quantum";
import { zShape, type EventRecord } from "../app/engine";

const INK = "#cfe3ff";
const DIM = "#6f86a6";
const C1 = "#ffa24a";
const C2 = "#58c8ff";
const C3 = "#ff6fb0";
const C4 = "#8cff9a";

function frame(el: HTMLElement, w: number, h: number, m = { l: 46, r: 46, t: 14, b: 30 }) {
  d3.select(el).selectAll("*").remove();
  const svg = d3.select(el).append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("width", "100%").attr("height", "100%");
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  return { svg, g, iw: w - m.l - m.r, ih: h - m.t - m.b };
}

function axisStyle(sel: d3.Selection<SVGGElement, unknown, null, undefined>) {
  sel.selectAll("path,line").attr("stroke", DIM);
  sel.selectAll("text").attr("fill", INK).attr("font-size", 10);
}

function legend(g: d3.Selection<SVGGElement, unknown, null, undefined>, items: [string, string][], x: number, y: number) {
  items.forEach(([c, t], i) => {
    g.append("rect").attr("x", x).attr("y", y + i * 14 - 7).attr("width", 10).attr("height", 3).attr("fill", c);
    g.append("text").attr("x", x + 14).attr("y", y + i * 14).attr("fill", INK).attr("font-size", 10).text(t);
  });
}

/** 램프 기록: 에너지 E, 자기장 B, 바퀴당 복사 손실 U₀, 동기 위상 φs */
export function rampChart(el: HTMLElement, st: Stats, eTop: number) {
  const W = 860,
    H = 230;
  const { g, iw, ih } = frame(el, W, H);
  const hist = st.history;
  if (hist.length < 2) {
    g.append("text").attr("x", iw / 2).attr("y", ih / 2).attr("text-anchor", "middle").attr("fill", DIM).text("가속을 시작하면 그래프를 그린다");
    return;
  }
  const x = d3.scaleLinear().domain(d3.extent(hist, (d) => d.turn) as [number, number]).range([0, iw]);
  const yE = d3.scaleLinear().domain([0, Math.max(eTop, d3.max(hist, (d) => d.E)!) * 1.05]).range([ih, 0]);
  const yB = d3.scaleLinear().domain([0, d3.max(hist, (d) => d.B)! * 1.1 || 1]).range([ih, 0]);
  const ax = g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(6));
  axisStyle(ax);
  axisStyle(g.append("g").call(d3.axisLeft(yE).ticks(5)));
  axisStyle(g.append("g").attr("transform", `translate(${iw},0)`).call(d3.axisRight(yB).ticks(5)));
  g.append("path").datum(hist).attr("fill", "none").attr("stroke", C1).attr("stroke-width", 2).attr("d", d3.line<(typeof hist)[0]>().x((d) => x(d.turn)).y((d) => yE(d.E)));
  g.append("path").datum(hist).attr("fill", "none").attr("stroke", C2).attr("stroke-width", 1.5).attr("stroke-dasharray", "4 3").attr("d", d3.line<(typeof hist)[0]>().x((d) => x(d.turn)).y((d) => yB(d.B)));
  // φs 는 0..180° 를 아래 띠에
  const yP = d3.scaleLinear().domain([90, 180]).range([ih, ih * 0.55]);
  g.append("path").datum(hist).attr("fill", "none").attr("stroke", C3).attr("stroke-width", 1.2).attr("opacity", 0.8).attr("d", d3.line<(typeof hist)[0]>().x((d) => x(d.turn)).y((d) => yP(Math.max(90, Math.min(180, (d.phi * 180) / Math.PI)))));
  const yA = d3.scaleLinear().domain([0, st.total || 1]).range([ih, 0]);
  g.append("path").datum(hist).attr("fill", "none").attr("stroke", C4).attr("stroke-width", 1).attr("opacity", 0.7).attr("d", d3.line<(typeof hist)[0]>().x((d) => x(d.turn)).y((d) => yA(d.alive)));
  g.append("text").attr("x", -34).attr("y", -3).attr("fill", C1).attr("font-size", 10).text("E [GeV]");
  g.append("text").attr("x", iw - 4).attr("y", -3).attr("fill", C2).attr("font-size", 10).text("B [T]");
  g.append("text").attr("x", iw / 2).attr("y", ih + 26).attr("fill", DIM).attr("font-size", 10).attr("text-anchor", "middle").text("화면 바퀴 수");
  legend(g, [[C1, "에너지 E"], [C2, "쌍극 자기장 B"], [C3, "동기 위상 φs (90°–180°)"], [C4, "살아 있는 입자"]], 8, 10);
}

/** 불변 질량 히스토그램: 미리 만든 표본(회색 막대) + 이번 실행에서 모은 사건(색 점) */
export function massChart(el: HTMLElement, key: "mll" | "myy" | "m4l", sample: Float32Array, live: number[]) {
  const W = 860,
    H = 230;
  const { g, iw, ih } = frame(el, W, H);
  const dom: Record<string, [number, number]> = { mll: [60, 120], myy: [100, 160], m4l: [80, 180] };
  const [a, b] = dom[key];
  const nb = 60;
  const bins = new Array(nb).fill(0);
  for (const v of sample) if (v >= a && v < b) bins[Math.floor(((v - a) / (b - a)) * nb)]++;
  const lb = new Array(nb).fill(0);
  for (const v of live) if (v >= a && v < b) lb[Math.floor(((v - a) / (b - a)) * nb)]++;
  const x = d3.scaleLinear().domain([a, b]).range([0, iw]);
  const y = d3.scaleLinear().domain([0, d3.max(bins)! * 1.1 || 1]).range([ih, 0]);
  const yl = d3.scaleLinear().domain([0, Math.max(3, d3.max(lb)!) * 1.15]).range([ih, 0]);
  axisStyle(g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(8)));
  axisStyle(g.append("g").call(d3.axisLeft(y).ticks(4)));
  axisStyle(g.append("g").attr("transform", `translate(${iw},0)`).call(d3.axisRight(yl).ticks(4)));
  const bw = iw / nb;
  g.selectAll("rect.s")
    .data(bins)
    .join("rect")
    .attr("x", (_, i) => i * bw + 0.5)
    .attr("width", bw - 1)
    .attr("y", (d) => y(d))
    .attr("height", (d) => ih - y(d))
    .attr("fill", "#3b5a82")
    .attr("opacity", 0.75);
  g.selectAll("circle.l")
    .data(lb.map((v, i) => [i, v] as [number, number]).filter((d) => d[1] > 0))
    .join("circle")
    .attr("cx", (d) => (d[0] + 0.5) * bw)
    .attr("cy", (d) => yl(d[1]))
    .attr("r", 3.5)
    .attr("fill", C1);
  const lab = { mll: "m(ℓ⁺ℓ⁻) [GeV] — Z 봉우리 91.19", myy: "m(γγ) [GeV] — 힉스 봉우리 125", m4l: "m(4ℓ) [GeV] — Z 봉우리 91 + 힉스 125" }[key];
  g.append("text").attr("x", iw / 2).attr("y", ih + 26).attr("fill", DIM).attr("font-size", 10).attr("text-anchor", "middle").text(lab);
  legend(g, [["#3b5a82", `몬테카를로 표본 ${sample.length.toLocaleString()}개`], [C1, `이 실행에서 본 사건 ${live.length}개`]], iw - 190, 10);
}

/** Z 공명선: 중성미자 2·3·4 세대 + 지금 √s */
export function zChart(el: HTMLElement, rs: number) {
  const W = 860,
    H = 230;
  const { g, iw, ih } = frame(el, W, H);
  const x = d3.scaleLinear().domain([86, 97]).range([0, iw]);
  const y = d3.scaleLinear().domain([0, 1.25]).range([ih, 0]);
  axisStyle(g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(8)));
  axisStyle(g.append("g").call(d3.axisLeft(y).ticks(5)));
  const xs = d3.range(86, 97.01, 0.05);
  const cols = [C4, C1, C3];
  [2, 3, 4].forEach((n, i) => {
    g.append("path")
      .datum(xs)
      .attr("fill", "none")
      .attr("stroke", cols[i])
      .attr("stroke-width", n === 3 ? 2.4 : 1.4)
      .attr("stroke-dasharray", n === 3 ? null : "5 3")
      .attr("d", d3.line<number>().x((d) => x(d)).y((d) => y(zShape(d, n))));
  });
  if (rs >= 86 && rs <= 97) {
    g.append("line").attr("x1", x(rs)).attr("x2", x(rs)).attr("y1", 0).attr("y2", ih).attr("stroke", C2).attr("stroke-width", 1.5);
    g.append("circle").attr("cx", x(rs)).attr("cy", y(zShape(rs))).attr("r", 5).attr("fill", C2);
  }
  g.append("text").attr("x", iw / 2).attr("y", ih + 26).attr("fill", DIM).attr("font-size", 10).attr("text-anchor", "middle").text(`√s [GeV] · 지금 √s = ${rs.toFixed(2)} GeV`);
  legend(g, [[C4, "중성미자 2세대"], [C1, "3세대 (자연)"], [C3, "4세대"], [C2, "지금 충돌 에너지"]], 8, 10);
}

/** η–φ 열량계 지도 (가로 에너지 E_T) */
export function etaPhiChart(el: HTMLElement, ev: EventRecord | null) {
  const W = 860,
    H = 230;
  const { g, iw, ih } = frame(el, W, H, { l: 46, r: 20, t: 14, b: 30 });
  const x = d3.scaleLinear().domain([-3, 3]).range([0, iw]);
  const y = d3.scaleLinear().domain([-Math.PI, Math.PI]).range([ih, 0]);
  axisStyle(g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(7)));
  axisStyle(g.append("g").call(d3.axisLeft(y).tickValues([-3, -2, -1, 0, 1, 2, 3])));
  const ne = 30,
    np = 36;
  const grid = new Array(ne * np).fill(0);
  const gEm = new Array(ne * np).fill(0);
  if (ev)
    for (const t of ev.towers) {
      if (Math.abs(t.eta) >= 3) continue;
      const i = Math.floor(((t.eta + 3) / 6) * ne);
      const j = Math.floor(((t.phi + Math.PI) / (2 * Math.PI)) * np) % np;
      grid[j * ne + i] += t.E;
      if (t.em) gEm[j * ne + i] += t.E;
    }
  const mx = d3.max(grid) || 1;
  const cw = iw / ne,
    ch = ih / np;
  const col = d3.scaleSequential(d3.interpolateInferno).domain([0, Math.log1p(mx)]);
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "#0b1220");
  for (let j = 0; j < np; j++)
    for (let i = 0; i < ne; i++) {
      const v = grid[j * ne + i];
      if (v <= 0) continue;
      g.append("rect")
        .attr("x", i * cw)
        .attr("y", ih - (j + 1) * ch)
        .attr("width", cw - 0.5)
        .attr("height", ch - 0.5)
        .attr("fill", col(Math.log1p(v)))
        .attr("stroke", gEm[j * ne + i] > v * 0.5 ? "#ff5577" : "none");
    }
  g.append("text").attr("x", iw / 2).attr("y", ih + 26).attr("fill", DIM).attr("font-size", 10).attr("text-anchor", "middle").text("유사 빠르기 η  (세로: 방위각 φ, 칸 색 = 가로 에너지 E_T, 빨간 테두리 = 전자기)");
  if (!ev) g.append("text").attr("x", iw / 2).attr("y", ih / 2).attr("text-anchor", "middle").attr("fill", DIM).text("충돌 사건이 나오면 그린다");
}

// ── 파인먼 그림 ──
type FLine = { a: [number, number]; b: [number, number]; kind: "f" | "af" | "boson" | "gluon" | "scalar"; label?: string; lp?: [number, number] };
function fey(name: string): { lines: FLine[]; title: string } {
  const L = 20,
    R = 300,
    T = 20,
    B = 160,
    v1: [number, number] = [110, 90],
    v2: [number, number] = [210, 90];
  const s = (inA: string, inB: string, mid: string, oA: string, oB: string, midKind: FLine["kind"] = "boson", inKind: FLine["kind"] = "f"): FLine[] => [
    { a: [L, T], b: v1, kind: inKind, label: inA, lp: [L, T - 6] },
    { a: [L, B], b: v1, kind: inKind === "f" ? "af" : inKind, label: inB, lp: [L, B + 14] },
    { a: v1, b: v2, kind: midKind, label: mid, lp: [160, 78] },
    { a: v2, b: [R, T], kind: "f", label: oA, lp: [R - 10, T - 6] },
    { a: v2, b: [R, B], kind: "af", label: oB, lp: [R - 10, B + 14] },
  ];
  switch (name) {
    case "qq_s_Z_ll":
      return { lines: s("q", "q̄", "Z/γ*", "ℓ⁻", "ℓ⁺"), title: "드렐–얀: q q̄ → Z → ℓ⁺ℓ⁻" };
    case "qq_s_W_lnu":
      return { lines: s("u", "d̄", "W⁺", "ℓ⁺", "ν"), title: "u d̄ → W⁺ → ℓ⁺ ν" };
    case "gg_s_tt":
      return { lines: s("g", "g", "g", "t", "t̄", "gluon", "gluon"), title: "글루온 융합: g g → t t̄" };
    case "gg_t_gg":
      return {
        title: "쿼크·글루온 산란 (t-통로)",
        lines: [
          { a: [L, T], b: [160, 50], kind: "gluon", label: "g", lp: [L, T - 6] },
          { a: [160, 50], b: [R, T], kind: "gluon", label: "g", lp: [R - 10, T - 6] },
          { a: [L, B], b: [160, 130], kind: "f", label: "q", lp: [L, B + 14] },
          { a: [160, 130], b: [R, B], kind: "f", label: "q", lp: [R - 10, B + 14] },
          { a: [160, 50], b: [160, 130], kind: "gluon", label: "g", lp: [170, 92] },
        ],
      };
    case "gg_H_yy":
    case "gg_H_ZZ": {
      const yy = name === "gg_H_yy";
      return {
        title: yy ? "글루온 융합 힉스: g g → (t 고리) → H → γγ" : "g g → H → Z Z* → 4ℓ",
        lines: [
          { a: [L, T], b: [80, 60], kind: "gluon", label: "g", lp: [L, T - 6] },
          { a: [L, B], b: [80, 120], kind: "gluon", label: "g", lp: [L, B + 14] },
          { a: [80, 60], b: [80, 120], kind: "f", label: "t", lp: [60, 94] },
          { a: [80, 60], b: [130, 90], kind: "f" },
          { a: [80, 120], b: [130, 90], kind: "af" },
          { a: [130, 90], b: [210, 90], kind: "scalar", label: "H", lp: [168, 78] },
          { a: [210, 90], b: [R, T], kind: yy ? "boson" : "boson", label: yy ? "γ" : "Z", lp: [R - 10, T - 6] },
          { a: [210, 90], b: [R, B], kind: "boson", label: yy ? "γ" : "Z*", lp: [R - 10, B + 14] },
        ],
      };
    }
    case "ee_s_Z_qq":
      return { lines: s("e⁻", "e⁺", "Z", "q", "q̄"), title: "e⁺e⁻ → Z → q q̄ (제트 둘)" };
    case "ee_s_Z_mumu":
      return { lines: s("e⁻", "e⁺", "Z", "μ⁻", "μ⁺"), title: "e⁺e⁻ → Z → μ⁺μ⁻" };
    case "ee_s_Z_ee":
      return { lines: s("e⁻", "e⁺", "Z", "e⁻", "e⁺"), title: "e⁺e⁻ → Z → e⁺e⁻ (+ t-통로 바바 산란)" };
    case "ee_s_Z_tautau":
      return { lines: s("e⁻", "e⁺", "Z", "τ⁻", "τ⁺"), title: "e⁺e⁻ → Z → τ⁺τ⁻" };
    case "ee_s_Z_nunu":
      return { lines: s("e⁻", "e⁺", "Z", "ν", "ν̄"), title: "e⁺e⁻ → Z → ν ν̄ (검출기에 흔적 없음)" };
    case "ee_WW":
      return {
        title: "e⁺e⁻ → W⁺W⁻ (중성미자 t-통로)",
        lines: [
          { a: [L, T], b: [160, 50], kind: "f", label: "e⁻", lp: [L, T - 6] },
          { a: [160, 50], b: [R, T], kind: "boson", label: "W⁻", lp: [R - 10, T - 6] },
          { a: [L, B], b: [160, 130], kind: "af", label: "e⁺", lp: [L, B + 14] },
          { a: [160, 130], b: [R, B], kind: "boson", label: "W⁺", lp: [R - 10, B + 14] },
          { a: [160, 50], b: [160, 130], kind: "f", label: "ν", lp: [170, 92] },
        ],
      };
  }
  return { lines: [], title: "" };
}

export function feynChart(el: HTMLElement, name: string) {
  d3.select(el).selectAll("*").remove();
  const svg = d3.select(el).append("svg").attr("viewBox", "0 0 860 230").attr("width", "100%").attr("height", "100%");
  const { lines, title } = fey(name);
  const g = svg.append("g").attr("transform", "translate(270,26)");
  svg.append("text").attr("x", 430).attr("y", 16).attr("text-anchor", "middle").attr("fill", INK).attr("font-size", 12).text(title || "충돌 사건이 나오면 그 과정의 파인먼 그림을 그린다");
  const wave = (a: [number, number], b: [number, number], amp: number, n: number, loop: boolean) => {
    const dx = b[0] - a[0],
      dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    const ux = dx / len,
      uy = dy / len;
    const pts: [number, number][] = [];
    const N = 120;
    for (let i = 0; i <= N; i++) {
      const t = i / N;
      const ph = t * n * 2 * Math.PI;
      const off = amp * Math.sin(ph);
      const along = loop ? t * len + amp * 0.9 * Math.cos(ph) - amp * 0.9 : t * len;
      pts.push([a[0] + ux * along - uy * off, a[1] + uy * along + ux * off]);
    }
    return d3.line()(pts)!;
  };
  for (const l of lines) {
    const len = Math.hypot(l.b[0] - l.a[0], l.b[1] - l.a[1]);
    if (l.kind === "boson") g.append("path").attr("d", wave(l.a, l.b, 5, Math.max(3, Math.round(len / 12)), false)).attr("fill", "none").attr("stroke", C2).attr("stroke-width", 1.8);
    else if (l.kind === "gluon") g.append("path").attr("d", wave(l.a, l.b, 5, Math.max(4, Math.round(len / 9)), true)).attr("fill", "none").attr("stroke", C4).attr("stroke-width", 1.6);
    else if (l.kind === "scalar") g.append("line").attr("x1", l.a[0]).attr("y1", l.a[1]).attr("x2", l.b[0]).attr("y2", l.b[1]).attr("stroke", C3).attr("stroke-width", 2).attr("stroke-dasharray", "6 4");
    else {
      g.append("line").attr("x1", l.a[0]).attr("y1", l.a[1]).attr("x2", l.b[0]).attr("y2", l.b[1]).attr("stroke", C1).attr("stroke-width", 2);
      // 화살표 (반입자는 거꾸로)
      const mx = (l.a[0] + l.b[0]) / 2,
        my = (l.a[1] + l.b[1]) / 2;
      const ang = (Math.atan2(l.b[1] - l.a[1], l.b[0] - l.a[0]) * 180) / Math.PI + (l.kind === "af" ? 180 : 0);
      g.append("path").attr("d", "M-5,-4 L5,0 L-5,4 Z").attr("fill", C1).attr("transform", `translate(${mx},${my}) rotate(${ang})`);
    }
    if (l.label && l.lp) g.append("text").attr("x", l.lp[0]).attr("y", l.lp[1]).attr("fill", INK).attr("font-size", 13).text(l.label);
  }
  const vs = new Set<string>();
  for (const l of lines) for (const p of [l.a, l.b]) if (p[0] > 20 && p[0] < 300) vs.add(p.join(","));
  vs.forEach((k) => {
    const [x, y] = k.split(",").map(Number);
    g.append("circle").attr("cx", x).attr("cy", y).attr("r", 3).attr("fill", "#fff");
  });
}

/** QuTiP: 보손이 남아 있을 확률 P_X(t) + 갈래별 누적 확률 + 양자 도약 표본 */
export function decayChart(el: HTMLElement, d: DecayInfo | undefined, highlight = -1) {
  const W = 860,
    H = 230;
  const { g, iw, ih } = frame(el, W, H, { l: 46, r: 150, t: 14, b: 30 });
  if (!d) return;
  const x = d3.scaleLinear().domain([0, d.t[d.t.length - 1]]).range([0, iw]);
  const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
  axisStyle(g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(6)));
  axisStyle(g.append("g").call(d3.axisLeft(y).ticks(5)));
  const pal = d3.schemeTableau10;
  // 누적 면적
  const stack: number[][] = d.t.map((_, i) => {
    let acc = 0;
    return d.pC.map((row) => (acc += row[i]));
  });
  d.pC.forEach((_, c) => {
    const area = d3
      .area<number>()
      .x((_, i) => x(d.t[i]))
      .y0((_, i) => y(c ? stack[i][c - 1] : 0))
      .y1((_, i) => y(stack[i][c]));
    g.append("path").datum(d.t).attr("d", area).attr("fill", pal[c % 10]).attr("opacity", c === highlight ? 0.95 : 0.55);
  });
  g.append("path").datum(d.t).attr("fill", "none").attr("stroke", "#fff").attr("stroke-width", 2).attr("d", d3.line<number>().x((t) => x(t)).y((_, i) => y(d.pX[i])));
  // 양자 도약 표본 (mcsolve 궤적 40개)
  d.jumps.slice(0, 60).forEach((j, i) => {
    g.append("circle").attr("cx", x(Math.min(j[0], d.t[d.t.length - 1]))).attr("cy", ih - 4 - (i % 12) * 3).attr("r", 1.8).attr("fill", pal[j[1] % 10]);
  });
  g.append("text").attr("x", iw / 2).attr("y", ih + 26).attr("fill", DIM).attr("font-size", 10).attr("text-anchor", "middle").text(`시간 [수명 1/Γ 단위] · ${d.name} 수명 ${d.lifetime_s.toExponential(2)} s`);
  d.channels.forEach((c, i) => {
    g.append("rect").attr("x", iw + 10).attr("y", i * 16 + 2).attr("width", 10).attr("height", 10).attr("fill", pal[i % 10]).attr("opacity", i === highlight ? 1 : 0.7);
    g.append("text")
      .attr("x", iw + 24)
      .attr("y", i * 16 + 11)
      .attr("fill", i === highlight ? "#fff" : INK)
      .attr("font-weight", i === highlight ? 700 : 400)
      .attr("font-size", 10)
      .text(`${c} ${(d.br[i] * 100).toFixed(1)}%`);
  });
  g.append("text").attr("x", iw + 10).attr("y", d.channels.length * 16 + 16).attr("fill", "#fff").attr("font-size", 10).text("── 남아 있을 확률");
}
