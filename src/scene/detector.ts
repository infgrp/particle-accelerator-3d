// 범용 검출기 (절개) + 사건 표시: 나선 비적 · 비적 점 · 열량계 탑 · 체렌코프 고리 · 사라진 가로 에너지
import * as THREE from "three";
import { BEAM_Y, S_IP } from "../sim/geometry";
import { at, circle, extrude, type Label } from "./machine";
import type { World } from "./world";
import type { Sparks } from "./sparks";
import { gauss } from "./sparks";

export const IP = new THREE.Vector3(0, BEAM_Y, -78);
export const B_SOL = 3.8;
export const R_SOL = 2.95;
export const IRON_IN = 3.5;
export const IRON_OUT = 7.0;
export const N_AEROGEL = 1.03;
const KEEP_A0 = Math.PI * 0.62; // 절개: (u 바깥, v 위) 평면에서 남기는 각 범위
const KEEP_A1 = Math.PI * 1.9;

export interface EvParticle {
  pdg: number;
  p: THREE.Vector3; // 화면 좌표 운동량 [GeV] (x = 빔 축)
  E: number;
  m: number;
  q: number;
  kind: "e" | "mu" | "gamma" | "had" | "nhad" | "nu";
  /** 생성 꼭짓점 [m] (충돌점 기준 화면 좌표) — τ 붕괴 생성물만 0 이 아니다 */
  v: THREE.Vector3;
}

export interface EventView {
  proc: string;
  particles: EvParticle[];
  tracks: { pts: Float32Array; kind: EvParticle["kind"]; q: number; pt: number; p: number; beta: number }[];
  towers: { dir: THREE.Vector3; E: number; em: boolean; src?: number }[];
  met: THREE.Vector3;
  masses: { mll?: number; myy?: number; m4l?: number; mjj?: number };
  /** τ 비행 거리 [m] (붕괴 꼭짓점까지) */
  tauL: number[];
}

export const KIND_COL: Record<EvParticle["kind"], number> = {
  e: 0x3dff8a,
  mu: 0xff3b3b,
  gamma: 0xffe36b,
  had: 0xffd9a8,
  nhad: 0xb07cff,
  nu: 0xff4fd8,
};

export function classify(pdg: number): { kind: EvParticle["kind"]; q: number; m: number } {
  const a = Math.abs(pdg);
  const s = Math.sign(pdg);
  switch (a) {
    case 11:
      return { kind: "e", q: -s, m: 0.000511 };
    case 13:
      return { kind: "mu", q: -s, m: 0.10566 };
    case 22:
      return { kind: "gamma", q: 0, m: 0 };
    case 12:
    case 14:
    case 16:
      return { kind: "nu", q: 0, m: 0 };
    case 211:
      return { kind: "had", q: s, m: 0.13957 };
    case 321:
      return { kind: "had", q: s, m: 0.49368 };
    case 2212:
      return { kind: "had", q: s, m: 0.93827 };
    case 2112:
      return { kind: "nhad", q: 0, m: 0.93957 };
    default:
      return { kind: "nhad", q: 0, m: 0.5 };
  }
}

const trackVert = /* glsl */ `
attribute float aT;
attribute vec3 aCol;
varying float vT;
varying vec3 vCol;
varying float vDist;
void main() {
  vT = aT; vCol = aCol;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vDist = -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
const trackFrag = /* glsl */ `
uniform float uTime;
uniform float uFade;
uniform float uNear;
varying float vT;
varying vec3 vCol;
varying float vDist;
void main() {
  if (vT > uTime) discard;
  float head = exp(-(uTime - vT) * 6.0);
  // 다발을 타고 검출기 안을 지날 때: 눈앞(1 m 안)의 비적은 기둥처럼 커 보이므로 흐리게
  float k = mix(1.0, smoothstep(0.15, 1.0, vDist), uNear);
  if (k < 0.01) discard;
  gl_FragColor = vec4(vCol * (1.1 + 3.0 * head) * k, uFade * k);
}`;

export class DetectorView {
  group = new THREE.Group();
  eventGroup = new THREE.Group();
  labels: Label[] = [];
  trackMat: THREE.ShaderMaterial;
  ecalMesh: THREE.InstancedMesh | null = null;
  current: EventView | null = null;
  evTime = 0;
  private towerMesh: THREE.InstancedMesh | null = null;
  private towerData: { m: THREE.Matrix4; h: number; t0: number }[] = [];
  private richRings: THREE.LineLoop[] = [];
  private metArrow: THREE.ArrowHelper | null = null;
  private hitMesh: THREE.InstancedMesh | null = null;
  private pending: { t: number; fn: () => void }[] = [];
  private flash: THREE.PointLight;

  constructor(private world: World, private sparks: Sparks) {
    world.scene.add(this.group);
    world.scene.add(this.eventGroup);
    this.trackMat = new THREE.ShaderMaterial({
      vertexShader: trackVert,
      fragmentShader: trackFrag,
      uniforms: { uTime: { value: 0 }, uFade: { value: 1 }, uNear: { value: 0 } },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.flash = new THREE.PointLight(0xffffff, 0, 14, 1.5);
    this.flash.position.copy(IP);
    world.scene.add(this.flash);
  }

  /** 절개로 떼어 낸 조각 — 다발을 타고 검출기 안을 지날 때만 붙여 닫힌 원통으로 보인다 */
  cutFill = new THREE.Group();
  /** 붉은 끝뚜껑 — 다발을 타고 지날 때는 화면을 붉은 벽으로 덮으므로 숨긴다 */
  endcaps = new THREE.Group();

  build() {
    this.buildPart(this.group, KEEP_A0, KEEP_A1);
    // 떼어 낸 쪽 (각 범위가 작으므로 나눔 수도 그만큼 줄인다)
    this.buildPart(this.cutFill, KEEP_A1, KEEP_A0 + 2 * Math.PI);
    // 안쪽을 지나며 보면 반짝이는 금속(솔레노이드)이 동굴 조명을 그대로 비춰 하얗게 번지므로 덜 반짝이게
    const dull = new Map<THREE.Material, THREE.Material>();
    this.cutFill.traverse((o) => {
      const m = o as THREE.Mesh;
      const mat = m.material as THREE.MeshStandardMaterial | undefined;
      if (!m.isMesh || !mat || !(mat.metalness > 0.6)) return;
      if (!dull.has(mat)) {
        const c = mat.clone();
        c.metalness = 0.45;
        c.roughness = 0.65;
        dull.set(mat, c);
      }
      m.material = dull.get(mat)!;
    });
    this.cutFill.visible = false;
    this.world.scene.add(this.cutFill);
    this.labels.push(
      { pos: IP.clone().add(new THREE.Vector3(0, 7.6, 0)), text: "범용 검출기 (절개)", sub: "안쪽부터: 규소 비적 · 체렌코프 · 결정 열량계 · 하드론 열량계 · 솔레노이드 · 뮤온", range: 40 },
      { pos: IP.clone().add(new THREE.Vector3(2.0, 0.65, -0.5)), text: "규소 비적 검출기", sub: "대전 입자가 지난 점을 잰다", range: 8 },
      { pos: IP.clone().add(new THREE.Vector3(1.0, 1.25, -0.6)), text: "체렌코프 검출기", sub: "에어로젤 n = 1.03 · cos θ = 1/(nβ)", range: 8 },
      { pos: IP.clone().add(new THREE.Vector3(-1.0, 1.55, -0.4)), text: "전자기 열량계", sub: "PbWO₄ 결정 · 전자·광자를 멈춘다", range: 10 },
      { pos: IP.clone().add(new THREE.Vector3(-2.2, 2.45, -0.3)), text: "하드론 열량계", sub: "황동 + 섬광체", range: 12 },
      { pos: IP.clone().add(new THREE.Vector3(-3.2, 3.1, -0.4)), text: "초전도 솔레노이드 3.8 T", sub: "대전 입자의 비적을 휘게 해 운동량을 잰다", range: 15 },
      { pos: IP.clone().add(new THREE.Vector3(-5.0, 5.9, -0.8)), text: "뮤온 검출기 · 철 요크", sub: "뮤온만 여기까지 뚫고 나온다", range: 22 },
    );
  }

  private buildPart(group: THREE.Group, A0: number, A1: number) {
    const frac = (A1 - A0) / (2 * Math.PI);
    const inRange = (a: number) => {
      let x = a;
      while (x < A0) x += 2 * Math.PI;
      return x <= A1;
    };
    const hx = (s: number) => [S_IP - s, S_IP + s] as const;
    const keep = (r: number, n = 56) => circle(r, Math.max(6, Math.round(n * frac / 0.64)), 0, BEAM_Y, A0, A1);
    const cap = (rIn: number, rOut: number, n: number, s: number) => {
      const o = keep(rOut, n),
        i = keep(rIn, n);
      const pos: number[] = [],
        idx: number[] = [];
      const v = new THREE.Vector3();
      for (let k = 0; k < o.length; k++) {
        at(s, o[k][0], o[k][1], v);
        pos.push(v.x, v.y, v.z);
        at(s, i[k][0], i[k][1], v);
        pos.push(v.x, v.y, v.z);
        if (k < o.length - 1) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      return g;
    };
    const shell = (rIn: number, rOut: number, half: number, mat: THREE.Material, n = 56) => {
      const [a, b] = hx(half);
      const outer = keep(rOut, n);
      const inner = keep(rIn, n).reverse();
      const prof = [...outer, ...inner, outer[0]];
      const g = extrude(prof as [number, number][], a, b, Math.min(1, half), 1, 1);
      const m = new THREE.Mesh(g, mat);
      group.add(m);
      // 끝면 (도넛 조각) — 껍질과 같은 점으로 만들어 이음매가 맞는다
      for (const s of [a, b]) group.add(new THREE.Mesh(cap(rIn, rOut, n, s), mat));
      return m;
    };
    // 규소 비적 검출기 (픽셀 + 띠)
    const si = new THREE.MeshStandardMaterial({ color: 0x6f8fb8, metalness: 0, roughness: 0.75, transparent: true, opacity: 0.1, depthWrite: false, side: THREE.DoubleSide, envMapIntensity: 0.3 });
    for (const r of [0.04, 0.07, 0.11, 0.16, 0.25, 0.34, 0.43, 0.52, 0.61, 0.7, 0.82, 0.94, 1.06]) {
      const [a, b] = hx(r < 0.2 ? 0.6 : 2.7);
      group.add(new THREE.Mesh(extrude(keep(r, 40), a, b, 0.5), si));
    }
    // 체렌코프 (에어로젤 + 광검출 면)
    const aero = new THREE.MeshStandardMaterial({ color: 0x9fd0ff, roughness: 0.8, metalness: 0, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 0.3 });
    shell(1.13, 1.17, 2.75, aero);
    const pmt = new THREE.MeshStandardMaterial({ color: 0x1b2433, metalness: 0.5, roughness: 0.4, side: THREE.DoubleSide });
    shell(1.22, 1.24, 2.75, pmt);
    // 전자기 열량계: 텅스텐산납 결정 (인스턴스)
    const nPhi = 96,
      nX = 36;
    const cryGeo = new THREE.BoxGeometry(0.16, 0.24, 0.07);
    const cryMat = new THREE.MeshStandardMaterial({ color: 0xd9c98e, roughness: 0.5, metalness: 0, envMapIntensity: 0.45 });
    const mats: THREE.Matrix4[] = [];
    for (let i = 0; i < nPhi; i++) {
      const a = (2 * Math.PI * i) / nPhi;
      if (!inRange(a)) continue;
      for (let j = 0; j < nX; j++) {
        const x = -2.9 + (5.8 * (j + 0.5)) / nX;
        const r = 1.42;
        const u = r * Math.cos(a),
          v = r * Math.sin(a);
        const p = new THREE.Vector3(IP.x + x, BEAM_Y + v, IP.z - u);
        const m4 = new THREE.Matrix4().lookAt(p, new THREE.Vector3(IP.x + x, BEAM_Y, IP.z), new THREE.Vector3(1, 0, 0));
        m4.setPosition(p);
        mats.push(m4);
      }
    }
    const ecal = new THREE.InstancedMesh(cryGeo, cryMat, mats.length);
    mats.forEach((m4, i) => ecal.setMatrixAt(i, m4));
    group.add(ecal);
    if (group === this.group) this.ecalMesh = ecal;
    // 하드론 열량계: 황동 흡수판 + 섬광체 층
    const brass = new THREE.MeshStandardMaterial({ color: 0xb8924f, metalness: 0.8, roughness: 0.6, side: THREE.DoubleSide });
    const scint = new THREE.MeshStandardMaterial({ color: 0x3a6fd8, roughness: 0.5, emissive: 0x0a1a40, side: THREE.DoubleSide });
    for (let k = 0; k < 7; k++) {
      const r0 = 1.8 + k * 0.155;
      shell(r0, r0 + 0.11, 3.0, brass);
      shell(r0 + 0.11, r0 + 0.145, 3.0, scint);
    }
    // 초전도 솔레노이드
    const coil = new THREE.MeshStandardMaterial({ color: 0xc9ccd2, metalness: 0.95, roughness: 0.3, side: THREE.DoubleSide });
    shell(2.95, 3.3, 3.4, coil);
    // 되돌이 요크 (붉은 철) + 뮤온 검출 판
    const red = new THREE.MeshStandardMaterial({ color: 0xb3232b, metalness: 0.35, roughness: 0.5, side: THREE.DoubleSide });
    const chamber = new THREE.MeshStandardMaterial({ color: 0xb8bcc4, metalness: 0.4, roughness: 0.55, side: THREE.DoubleSide });
    for (const [r0, r1] of [
      [3.55, 3.95],
      [4.55, 5.05],
      [5.65, 6.15],
      [6.6, 6.95],
    ]) {
      shell(r0, r1, 6.4, red, 36);
      shell(r1 + 0.05, r1 + 0.3, 6.4, chamber, 36);
    }
    // 끝뚜껑 (붉은 원판)
    // 끝뚜껑은 −x 쪽에만 (카메라가 있는 +x 쪽은 열어 둔다) — 떼어 낸 조각에는 만들지 않는다
    if (group === this.group) group.add(this.endcaps);
    if (group === this.group) for (const [s0, s1] of [
      [6.6, 7.2],
      [7.6, 8.2],
      [8.6, 9.2],
    ]) {
      const prof = [...keep(6.95, 36), ...keep(0.4, 36).reverse()];
      prof.push(prof[0]);
      this.endcaps.add(new THREE.Mesh(extrude(prof as [number, number][], S_IP - s1, S_IP - s0, 0.6, 1, 1), red));
      for (const s of [S_IP - s1, S_IP - s0]) this.endcaps.add(new THREE.Mesh(cap(0.4, 6.95, 36, s), red));
    }
  }

  /** 사건 하나를 화면 비적·탑으로 만든다 */
  async show(ev: EventView) {
    this.clear();
    this.current = ev;
    this.evTime = 0;
    // 비적 관 (합친 기하)
    const pos: number[] = [],
      col: number[] = [],
      tt: number[] = [],
      idx: number[] = [];
    const tmp = new THREE.Color();
    const hits: THREE.Matrix4[] = [];
    const layers = [0.04, 0.07, 0.11, 0.16, 0.25, 0.34, 0.43, 0.52, 0.61, 0.7, 0.82, 0.94, 1.06];
    for (const tr of ev.tracks) {
      const pts = tr.pts;
      const n = pts.length / 4;
      if (n < 2) continue;
      const step = Math.max(1, Math.floor(n / 260));
      const P: THREE.Vector3[] = [];
      for (let i = 0; i < n; i += step) P.push(new THREE.Vector3(pts[i * 4], pts[i * 4 + 1], pts[i * 4 + 2]));
      P.push(new THREE.Vector3(pts[(n - 1) * 4], pts[(n - 1) * 4 + 1], pts[(n - 1) * 4 + 2]));
      const rad = tr.kind === "mu" ? 0.018 : tr.kind === "gamma" ? 0.004 : tr.kind === "e" ? 0.011 : 0.007;
      tmp.set(KIND_COL[tr.kind]);
      if (tr.kind === "had") tmp.lerp(new THREE.Color(0x6fb2ff), Math.min(1, 1 / (0.3 + tr.pt)));
      const base = pos.length / 3;
      let len = 0;
      const seg = 5;
      for (let i = 0; i < P.length; i++) {
        if (i) len += P[i].distanceTo(P[i - 1]);
        const t = (i < P.length - 1 ? P[i + 1].clone().sub(P[i]) : P[i].clone().sub(P[i - 1])).normalize();
        const nrm = Math.abs(t.y) < 0.9 ? new THREE.Vector3(0, 1, 0).cross(t).normalize() : new THREE.Vector3(1, 0, 0).cross(t).normalize();
        const bin = t.clone().cross(nrm);
        for (let j = 0; j < seg; j++) {
          const a = (2 * Math.PI * j) / seg;
          const p = P[i].clone().addScaledVector(nrm, Math.cos(a) * rad).addScaledVector(bin, Math.sin(a) * rad).add(IP);
          pos.push(p.x, p.y, p.z);
          col.push(tmp.r, tmp.g, tmp.b);
          tt.push(len / 3.0); // 화면 속도 3 m/s (슬로 모션)
        }
        // 규소 층 통과 점
        if (tr.q !== 0 && i) {
          const r0 = Math.hypot(P[i - 1].y, P[i - 1].z),
            r1 = Math.hypot(P[i].y, P[i].z);
          for (const L of layers)
            if ((r0 - L) * (r1 - L) < 0 && Math.abs(P[i].x) <= (L < 0.2 ? 0.6 : 2.7)) {
              const hp = P[i].clone().add(IP);
              hits.push(new THREE.Matrix4().makeTranslation(hp.x, hp.y, hp.z));
            }
        }
      }
      for (let i = 0; i < P.length - 1; i++)
        for (let j = 0; j < seg; j++) {
          const a = base + i * seg + j,
            b = base + i * seg + ((j + 1) % seg),
            c = a + seg,
            d = b + seg;
          idx.push(a, c, b, b, c, d);
        }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("aCol", new THREE.Float32BufferAttribute(col, 3));
    g.setAttribute("aT", new THREE.Float32BufferAttribute(tt, 1));
    g.setIndex(idx);
    const mesh = new THREE.Mesh(g, this.trackMat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 20;
    this.eventGroup.add(mesh);
    // 비적 점
    if (hits.length) {
      this.hitMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.016, 0.016, 0.016), new THREE.MeshBasicMaterial({ color: 0xbff6ff }), hits.length);
      hits.forEach((m4, i) => this.hitMesh!.setMatrixAt(i, m4));
      this.eventGroup.add(this.hitMesh);
    }
    // 열량계 탑
    const boxGeo = new THREE.BoxGeometry(0.11, 0.11, 1);
    boxGeo.translate(0, 0, 0.5);
    // 범례 색(전자기 = 빨강, 하드론 = 파랑)이 그대로 보이게 조명 없는 재질에 인스턴스 색을 쓴다
    // (예전 재질은 흰 자체 발광이 인스턴스 색을 덮어 탑이 모두 하얗게 보였다)
    const towerMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.towerMesh = new THREE.InstancedMesh(boxGeo, towerMat, Math.max(1, ev.towers.length));
    this.towerData = [];
    ev.towers.forEach((tw, i) => {
      const d = tw.dir.clone().normalize();
      // 원통(r) 또는 끝뚜껑(|x|) 에 닿는 곳
      const rt = Math.hypot(d.y, d.z);
      const rIn = tw.em ? 1.53 : 2.92;
      const xIn = tw.em ? 3.0 : 3.1;
      const s = Math.min(rt > 1e-6 ? rIn / rt : 1e9, Math.abs(d.x) > 1e-6 ? xIn / Math.abs(d.x) : 1e9);
      const p = d.clone().multiplyScalar(s).add(IP);
      const m4 = new THREE.Matrix4().lookAt(new THREE.Vector3(), d, new THREE.Vector3(0, 1, 0.001));
      m4.setPosition(p);
      const h = 0.15 + 0.32 * Math.log10(1 + tw.E);
      this.towerData.push({ m: m4, h, t0: (s / 3.0) * 1.0 });
      this.towerMesh!.setColorAt(i, new THREE.Color(tw.em ? 0xff3355 : 0x3d8bff));
    });
    this.towerMesh.count = ev.towers.length;
    this.eventGroup.add(this.towerMesh);
    // 체렌코프 고리
    for (const tr of ev.tracks) {
      if (tr.q === 0 || tr.beta * N_AEROGEL <= 1) continue;
      const pts = tr.pts;
      const n = pts.length / 4;
      for (let i = 1; i < n; i++) {
        const r0 = Math.hypot(pts[(i - 1) * 4 + 1], pts[(i - 1) * 4 + 2]);
        const r1 = Math.hypot(pts[i * 4 + 1], pts[i * 4 + 2]);
        if (r0 < 1.15 && r1 >= 1.15) {
          const p = new THREE.Vector3(pts[i * 4], pts[i * 4 + 1], pts[i * 4 + 2]);
          const prev = new THREE.Vector3(pts[(i - 1) * 4], pts[(i - 1) * 4 + 1], pts[(i - 1) * 4 + 2]);
          const dir = p.clone().sub(prev).normalize();
          const th = Math.acos(1 / (N_AEROGEL * tr.beta));
          this.cherenkov(p.add(IP), dir, th, tr.p);
          break;
        }
      }
    }
    // 사라진 가로 에너지 (중성미자)
    if (ev.met.length() > 5) {
      const d = ev.met.clone().normalize();
      this.metArrow = new THREE.ArrowHelper(d, IP, Math.min(5, 1 + ev.met.length() / 15), 0xff4fd8, 0.5, 0.25);
      this.metArrow.visible = false;
      this.eventGroup.add(this.metArrow);
      this.pending.push({ t: 0.6, fn: () => this.metArrow && (this.metArrow.visible = true) });
    }
    // 불꽃: 열량계에 닿는 순간 샤워
    ev.towers.forEach((tw, i) => {
      const td = this.towerData[i];
      this.pending.push({
        t: td.t0,
        fn: () => {
          const p = new THREE.Vector3().setFromMatrixPosition(td.m);
          const d = tw.dir.clone().normalize();
          const n = Math.min(260, 20 + Math.round(30 * Math.log10(1 + tw.E) * (tw.em ? 2 : 3)));
          this.sparks.burst(p, d, n, tw.em ? 1.2 : 1.6, tw.em ? 0.35 : 0.6, tw.em ? 0 : 1, tw.em ? 0.9 : 1.4);
        },
      });
    });
    // 제트 반짝임: 하드론 많은 방향으로
    for (const tr of ev.tracks)
      if (tr.kind === "had" && tr.p > 4) {
        const n = tr.pts.length / 4;
        const end = new THREE.Vector3(tr.pts[(n - 1) * 4], tr.pts[(n - 1) * 4 + 1], tr.pts[(n - 1) * 4 + 2]);
        const d = end.clone().normalize();
        this.pending.push({ t: 0.05, fn: () => this.sparks.burst(IP.clone(), d, 40, 2.2, 0.12, 5, 1.6) });
      }
    // 다발을 타고 안에 있을 때는 가까운 벽이 하얗게 타므로 섬광을 약하게
    this.pending.push({ t: 0.0, fn: () => (this.flash.intensity = this.trackMat.uniforms.uNear.value > 0 ? 4 : 35) });
  }

  private cherenkov(p: THREE.Vector3, dir: THREE.Vector3, th: number, pmag: number) {
    // 에어로젤(r 1.15)에서 광검출 면(r 1.23)까지 0.08 m → 고리 반지름 ≈ 0.08 tan θ
    const d = 0.08;
    const rad = d * Math.tan(th);
    const center = p.clone().addScaledVector(dir, d);
    const a = Math.abs(dir.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const u = a.clone().cross(dir).normalize();
    const v = dir.clone().cross(u);
    const pts: THREE.Vector3[] = [];
    const sparks: { o: THREE.Vector3; v: THREE.Vector3; type: number; life: number }[] = [];
    for (let i = 0; i < 48; i++) {
      const ph = (2 * Math.PI * i) / 48;
      const q = center.clone().addScaledVector(u, rad * Math.cos(ph)).addScaledVector(v, rad * Math.sin(ph));
      pts.push(q);
      const vel = q.clone().sub(p).normalize().multiplyScalar(0.25);
      sparks.push({ o: p.clone(), v: vel, type: 4, life: 0.35 });
    }
    const g = new THREE.BufferGeometry().setFromPoints(pts);
    const ring = new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: 0x5fa0ff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending }));
    this.eventGroup.add(ring);
    this.richRings.push(ring);
    const t = (1.15 / 3.0) * 1.0;
    this.pending.push({
      t,
      fn: () => {
        (ring.material as THREE.LineBasicMaterial).opacity = 1;
        this.sparks.spawn(sparks);
      },
    });
    void pmag;
  }

  clear() {
    for (const c of [...this.eventGroup.children]) {
      this.eventGroup.remove(c);
      const m = c as THREE.Mesh;
      m.geometry?.dispose?.();
    }
    this.richRings = [];
    this.metArrow = null;
    this.hitMesh = null;
    this.towerMesh = null;
    this.pending = [];
    this.current = null;
    this.trackMat.uniforms.uTime.value = 0;
    this.trackMat.uniforms.uFade.value = 1;
  }

  /** 사건 진행 (evTime: 화면 초) */
  update(dt: number) {
    this.flash.intensity *= Math.exp(-dt * 5);
    if (!this.current) return;
    this.evTime += dt;
    const t = this.evTime;
    this.trackMat.uniforms.uTime.value = t;
    this.pending = this.pending.filter((p) => {
      if (p.t <= t) {
        p.fn();
        return false;
      }
      return true;
    });
    if (this.towerMesh) {
      const m4 = new THREE.Matrix4();
      const sc = new THREE.Matrix4();
      this.towerData.forEach((td, i) => {
        const g = THREE.MathUtils.clamp((t - td.t0) / 0.6, 0, 1);
        const e = 1 - Math.pow(1 - g, 3);
        sc.makeScale(1, 1, Math.max(0.001, td.h * e));
        m4.copy(td.m).multiply(sc);
        this.towerMesh!.setMatrixAt(i, m4);
      });
      this.towerMesh.instanceMatrix.needsUpdate = true;
    }
    for (const r of this.richRings) {
      const m = r.material as THREE.LineBasicMaterial;
      if (m.opacity > 0) m.opacity = Math.max(0.25, m.opacity - dt * 0.4);
    }
  }

  /** 오래된 사건을 흐리게 */
  /** 다발 타고 달리기: 가까운 비적을 흐리게 하고 비적 점(작은 상자)을 숨긴다 */
  setRide(on: boolean) {
    this.trackMat.uniforms.uNear.value = on ? 1 : 0;
    if (this.hitMesh) this.hitMesh.visible = !on;
  }

  fade(f: number) {
    this.trackMat.uniforms.uFade.value = f;
  }
}

/** 대전 입자가 열량계 앞면(반지름 rFront, 끝면 |x| = 2.9 m)에 닿는 점 — 균일한 솔레노이드 장 속 나선.
 *  운동량 방위각은 회전각 α 만큼 돌고(q > 0 이면 줄어듦, wasm trace 와 같은 방향), 위치는 그 절반 방향의 현을 따라간다.
 *  닿지 못하고 비적 검출기 안에서 맴돌기만 하면 null (열량계에 에너지를 남기지 않는다). 중성 입자는 처음 방향 그대로. */
export function caloImpact(p: THREE.Vector3, q: number, rFront: number, v = new THREE.Vector3()): THREE.Vector3 | null {
  const pt = Math.hypot(p.y, p.z);
  if (q === 0 || pt < 1e-6) {
    // 곧게 가는 입자: 꼭짓점 v 에서 원통 r = rFront 또는 끝면 |x| = 2.9 까지
    const d = p.clone().normalize();
    const a = d.y * d.y + d.z * d.z,
      b = 2 * (v.y * d.y + v.z * d.z),
      c = v.y * v.y + v.z * v.z - rFront * rFront;
    const sR = a > 1e-12 ? (-b + Math.sqrt(Math.max(b * b - 4 * a * c, 0))) / (2 * a) : Infinity;
    const sX = Math.abs(d.x) > 1e-9 ? (Math.sign(d.x) * 2.9 - v.x) / d.x : Infinity;
    return v.clone().addScaledVector(d, Math.min(sR, sX));
  }
  const R = pt / (0.299792458 * B_SOL);
  const tanL = Math.abs(p.x) / pt;
  const aEnd = tanL > 1e-9 ? 2.9 / (tanL * R) : Infinity;
  const aBar = 2 * R >= rFront ? 2 * Math.asin(rFront / (2 * R)) : Infinity;
  const a = Math.min(aEnd, aBar);
  if (!isFinite(a) || R * a * Math.sqrt(1 + tanL * tanL) > 200) return null;
  const phi = Math.atan2(p.z, p.y) - Math.sign(q) * (a / 2);
  const r = 2 * R * Math.sin(a / 2);
  // 꼭짓점이 충돌점에서 몇 mm 떨어진 경우(τ 붕괴)는 같은 나선을 그만큼 옮긴 근사
  return new THREE.Vector3(Math.sign(p.x) * R * a * tanL, r * Math.cos(phi), r * Math.sin(phi)).add(v);
}

/** 계산된 비적(x, y, z, E 네 개씩)이 반지름 rFront 또는 끝면 |x| = 2.9 m 에 처음 닿는 점. 못 닿으면 null */
export function trackCross(pts: Float32Array, rFront: number): THREE.Vector3 | null {
  for (let i = 0; i < pts.length; i += 4) {
    if (Math.hypot(pts[i + 1], pts[i + 2]) >= rFront || Math.abs(pts[i]) >= 2.9) return new THREE.Vector3(pts[i], pts[i + 1], pts[i + 2]);
  }
  return null;
}

/** 사건 JSON → 화면 사건 (방위각 φ 만큼 돌림 = 파동함수 붕괴로 정해진 방향) */
export function buildEvent(raw: { proc: string; p: number[][] }, phi: number, smear = true): Omit<EventView, "tracks"> {
  const parts: EvParticle[] = [];
  const c = Math.cos(phi),
    s = Math.sin(phi);
  const met = new THREE.Vector3();
  const towers: EventView["towers"] = [];
  for (const q of raw.p) {
    if (q[6] !== 1) continue;
    const [pdg, px0, py0, pz, E] = q;
    const px = c * px0 - s * py0,
      py = s * px0 + c * py0;
    // 생성 꼭짓점 (물리 x, y, z [m]) — 없으면 충돌점
    const vx0 = q[7] ?? 0,
      vy0 = q[8] ?? 0,
      vz = q[9] ?? 0;
    const vx = c * vx0 - s * vy0,
      vy = s * vx0 + c * vy0;
    const v = new THREE.Vector3(vz, vy, -vx);
    const cl = classify(pdg);
    // 물리 좌표 (x, y, z = 빔 1 방향) → 화면 (x = 빔 1 방향, y = 위, z) — 오른손 좌표계를 지키려면 z_화면 = −x_물리
    const p = new THREE.Vector3(pz, py, -px);
    parts.push({ pdg, p, E, m: cl.m, q: cl.q, kind: cl.kind, v });
    if (cl.kind === "nu") met.add(new THREE.Vector3(0, py, -px));
    else if (cl.kind === "e" || cl.kind === "gamma") {
      // 전자기 샤워는 결정 앞면(r 1.30)에서 시작한다
      const d = caloImpact(p, cl.q, 1.3, v);
      if (d) towers.push({ dir: d, E: E * (smear ? 1 + 0.02 * gauss() : 1), em: true, src: parts.length - 1 });
    } else if (cl.kind === "had" || cl.kind === "nhad") {
      // 하드론 탑은 하드론 열량계 앞면(r 1.80)에 닿는 방향, 거기까지 못 가면 결정 열량계(r 1.30)에 남는다
      const d = caloImpact(p, cl.q, 1.8, v) ?? caloImpact(p, cl.q, 1.3, v);
      if (d) towers.push({ dir: d, E: E * (smear ? 1 + 0.08 * gauss() : 1), em: false, src: parts.length - 1 });
    }
  }
  // 불변 질량
  const lep = parts.filter((p) => p.kind === "e" || p.kind === "mu").sort((a, b) => b.E - a.E);
  const pho = parts.filter((p) => p.kind === "gamma" && p.E > 15).sort((a, b) => b.E - a.E);
  const mass = (list: EvParticle[]) => {
    let E = 0;
    const P = new THREE.Vector3();
    for (const x of list) {
      const f = smear ? 1 + 0.012 * gauss() : 1;
      E += x.E * f;
      P.addScaledVector(x.p, f);
    }
    return Math.sqrt(Math.max(E * E - P.lengthSq(), 0));
  };
  const masses: EventView["masses"] = {};
  if (lep.length >= 2) masses.mll = mass(lep.slice(0, 2));
  if (lep.length >= 4) masses.m4l = mass(lep.slice(0, 4));
  if (pho.length >= 2) masses.myy = mass(pho.slice(0, 2));
  // τ 비행 거리: τ 의 딸 입자 꼭짓점까지
  const tauL: number[] = [];
  raw.p.forEach((q, i) => {
    if (Math.abs(q[0]) !== 15) return;
    const d = raw.p.find((r) => r[5] === i && r.length >= 10);
    if (d) tauL.push(Math.hypot(d[7], d[8], d[9]));
  });
  return { proc: raw.proc, particles: parts, towers, met, masses, tauL };
}
