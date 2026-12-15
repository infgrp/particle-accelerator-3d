// 가속기 하드웨어: 터널 · 검출기 동굴 · 쌍극 자석(저온 용기) · 투명 절개 자석 · RF 공동 · 유리 관찰 구간 · 케이블
import * as THREE from "three";
import { BEAM_Y, CIRC, H, L, QUAD_LEN, R, RF_HALF, S_IP, S_RF, orbit } from "../sim/geometry";
import type { World } from "./world";

export const CAVERN_HALF = 15; // 검출기 동굴 반길이 (빔 방향)
export const CRYO_R = 0.58;
export const PIPE_R_ARC = 0.3;
export const PIPE_R_STR = 0.35;
const DIPOLES_PER_ARC = 6;
const GAP = 1.6;
export const GLASS_ARC_Q = 1; // 투명 절개 자석이 있는 원호 (북동)
export const GLASS_ARC_K = 2;

export interface Label {
  pos: THREE.Vector3;
  text: string;
  sub?: string;
  range: number;
}

/** 설계 궤도 s 에서 (u = 바깥 쪽, v = 위) 오프셋 점 */
export function at(s: number, u: number, v: number, out = new THREE.Vector3()) {
  const o = orbit(s);
  return out.set(o.x + o.nx * u, v, o.z + o.nz * u);
}

/** 단면(profile: [u, v] 목록)을 s0→s1 로 밀어낸 기하. uv = (단면 길이/uTile, s/vTile) */
export function extrude(profile: [number, number][], s0: number, s1: number, ds: number, uTile = 1, vTile = 1, closed = false): THREE.BufferGeometry {
  const n = Math.max(2, Math.ceil((s1 - s0) / ds) + 1);
  const m = profile.length;
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const plen = [0];
  for (let j = 1; j < m; j++) plen.push(plen[j - 1] + Math.hypot(profile[j][0] - profile[j - 1][0], profile[j][1] - profile[j - 1][1]));
  const v = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const s = s0 + ((s1 - s0) * i) / (n - 1);
    for (let j = 0; j < m; j++) {
      at(s, profile[j][0], profile[j][1], v);
      pos.push(v.x, v.y, v.z);
      uv.push(plen[j] / uTile, s / vTile);
    }
  }
  const mm = closed ? m : m - 1;
  for (let i = 0; i < n - 1; i++)
    for (let j = 0; j < mm; j++) {
      const j2 = (j + 1) % m;
      const a = i * m + j,
        b = i * m + j2,
        c = (i + 1) * m + j,
        d = (i + 1) * m + j2;
      // 닫힌 단면(자석·관·케이블)은 밖에서 보는 물체이므로 겉면이 바깥을 향하게 감는다.
      // 열린 단면(터널 벽·바닥)은 안에서 보므로 안쪽을 향한다.
      if (closed) idx.push(a, b, c, b, d, c);
      else idx.push(a, c, b, b, c, d);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

export function circle(r: number, n: number, cu = 0, cv = BEAM_Y, a0 = 0, a1 = Math.PI * 2): [number, number][] {
  const out: [number, number][] = [];
  const full = Math.abs(a1 - a0 - Math.PI * 2) < 1e-6;
  const cnt = full ? n : n + 1;
  for (let i = 0; i < cnt; i++) {
    const a = a0 + ((a1 - a0) * i) / n;
    out.push([cu + r * Math.cos(a), cv + r * Math.sin(a)]);
  }
  return out;
}

/** s 구간 [a, b] 를 동굴 구간을 빼고 나눈다 */
function outsideCavern(a: number, b: number): [number, number][] {
  const c0 = S_IP - CAVERN_HALF,
    c1 = S_IP + CAVERN_HALF;
  const res: [number, number][] = [];
  if (b <= c0 || a >= c1) return [[a, b]];
  if (a < c0) res.push([a, c0]);
  if (b > c1) res.push([c1, b]);
  return res;
}

export class MachineScene {
  group = new THREE.Group();
  labels: Label[] = [];
  /** 동굴 안 가는 빔관·깔때기 — 다발을 타고 빔 축 위를 지날 때 숨긴다 */
  cavernPipes: THREE.Mesh[] = [];
  glassMats: THREE.MeshPhysicalMaterial[] = [];
  glassUniforms = {
    uBunch: { value: Array.from({ length: 8 }, () => new THREE.Vector4(0, -100, 0, 0)) },
    uTime: { value: 0 },
    uGlow: { value: 1 },
  };
  fieldArrows: THREE.InstancedMesh | null = null;
  rfGlow: THREE.Mesh[] = [];
  roof = { value: 99 };
  cavernTop = new THREE.Group();

  /** 위에서 내려다볼 때 지붕을 잘라 낸다 (roof 보다 높은 부분 버림) */
  roofCut<T extends THREE.Material>(mat: T): T {
    const roof = this.roof;
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uRoof = roof;
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nvarying float vWY;")
        .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWY = (modelMatrix * vec4(transformed,1.0)).y;");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying float vWY;\nuniform float uRoof;")
        .replace("void main() {", "void main() {\n  if (vWY > uRoof) discard;");
    };
    return mat;
  }

  constructor(private world: World) {
    world.scene.add(this.group);
  }

  build() {
    this.tunnel();
    this.cavern();
    this.dipoles();
    this.glassDipole();
    this.straights();
    this.cables();
    this.lights();
  }

  private mats() {
    const w = this.world;
    return {
      wall: w.pbr("wall", [1, 1], { ao: true, color: 0xd8d4cc }),
      floor: w.pbr("floor", [1, 1], { ao: true, color: 0xc9c4ba }),
      cryo: w.pbr("cryo", [1, 1], { metal: 0.55, rough: 0.9, color: 0x7fa6ff }),
      steel: new THREE.MeshStandardMaterial({ color: 0xaab1ba, metalness: 0.9, roughness: 0.34 }),
      grate: w.pbr("grate", [1, 1], { metal: 0.7, rough: 1, ao: true }),
      copper: w.pbr("copper", [1, 1], { metal: 1, rough: 0.9 }),
      mli: (() => {
        const m = w.pbr("mli", [1, 1], { metal: 0.75, rough: 1 });
        m.normalScale.set(0.35, 0.35);
        return m;
      })(),
    };
  }

  private _m: ReturnType<MachineScene["mats"]> | null = null;
  get m() {
    return (this._m ??= this.mats());
  }

  /** 유리 재질 + 안쪽 빔 빛이 유리벽에 번지는 셰이더 (굴절률 1.5) */
  glass(tint = 0xdfefff, thickness = 0.04): THREE.MeshPhysicalMaterial {
    const mat = new THREE.MeshPhysicalMaterial({
      color: tint,
      metalness: 0,
      roughness: 0.04,
      transmission: 1,
      thickness,
      ior: 1.5,
      clearcoat: 1,
      clearcoatRoughness: 0.03,
      specularIntensity: 1,
      attenuationColor: new THREE.Color(0xcfe6ff),
      attenuationDistance: 2.5,
      side: THREE.DoubleSide,
      transparent: true,
    });
    const u = this.glassUniforms;
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uBunch = u.uBunch;
      sh.uniforms.uTime = u.uTime;
      sh.uniforms.uGlow = u.uGlow;
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vWorldP;")
        .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWorldP = (modelMatrix * vec4(transformed,1.0)).xyz;");
      sh.fragmentShader = sh.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
varying vec3 vWorldP;
uniform vec4 uBunch[8];
uniform float uTime;
uniform float uGlow;`,
        )
        .replace(
          "#include <emissivemap_fragment>",
          `#include <emissivemap_fragment>
// 다발에서 나온 빛이 유리벽에서 산란: 거리 제곱에 반비례 + 가우스 꼬리 (빔 1 주황, 빔 2 하늘)
vec3 glow = vec3(0.0);
for (int i = 0; i < 8; i++) {
  vec3 d = vWorldP - uBunch[i].xyz;
  float r2 = dot(d, d);
  float w = uBunch[i].w;
  vec3 c = i < 4 ? vec3(1.0, 0.62, 0.28) : vec3(0.35, 0.75, 1.0);
  glow += c * w * (0.9 * exp(-r2 / 1.2) + 0.06 / (0.2 + r2));
}
// 프레넬: 비스듬한 면일수록 밝게
float fres = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewPosition))), 3.0);
totalEmissiveRadiance += glow * uGlow * (0.35 + 1.2 * fres);`,
        );
    };
    this.glassMats.push(mat);
    return mat;
  }

  private tunnel() {
    // 터널 단면: 중심 (u 0.55, v 1.7) 반지름 2.4 원호 + 평평한 바닥
    const cu = 0.55,
      cv = 1.7,
      r = 2.4;
    const a0 = -Math.asin(cv / r); // 바닥과 만나는 각
    const arc: [number, number][] = [];
    const n = 28;
    // 오른쪽 바닥 → 위 → 왼쪽 바닥 (안쪽이 보이도록 순서)
    for (let i = 0; i <= n; i++) {
      const a = a0 + ((Math.PI - 2 * a0) * i) / n;
      arc.push([cu + r * Math.cos(a), cv + r * Math.sin(a)]);
    }
    const halfFloor = Math.sqrt(r * r - cv * cv);
    const floorProf: [number, number][] = [
      [cu - halfFloor, 0.001],
      [cu + halfFloor, 0.001],
    ];
    const walk: [number, number][] = [
      [0.85, 0.06],
      [cu + halfFloor - 0.05, 0.06],
    ];
    // 위에서 내려다볼 때 지붕을 잘라 낸다 (uRoof 보다 높은 부분 버림)
    const wm = this.roofCut(this.m.wall.clone());
    for (const [a, b] of outsideCavern(S_IP + CAVERN_HALF, S_IP - CAVERN_HALF + CIRC)) {
      const wall = extrude(arc, a, b, 1.0, 4, 4);
      this.group.add(new THREE.Mesh(wall, wm));
      const fl = extrude(floorProf, a, b, 1.0, 3, 3);
      this.group.add(new THREE.Mesh(fl, this.m.floor));
      // 바깥쪽 보행 통로(철망)
      const wk = extrude(walk, a, b, 1.0, 1.2, 1.2);
      const g = new THREE.Mesh(wk, this.m.grate);
      this.group.add(g);
    }
  }

  private cavern() {
    // 남쪽 직선 가운데 (x = 0, z = −78) 의 큰 동굴
    const cz = -(H + R);
    const W = 2 * CAVERN_HALF,
      D = 22,
      Hh = 17;
    const wall = this.m.wall.clone();
    wall.map = wall.map!.clone();
    wall.map.repeat.set(6, 4);
    wall.normalMap = wall.normalMap!.clone();
    wall.normalMap.repeat.set(6, 4);
    wall.side = THREE.BackSide;
    this.roofCut(wall);
    // 상자의 ±x 면(빔이 드나드는 끝벽)은 빼고, 터널 단면 모양 구멍을 낸 벽으로 따로 세운다
    // (예전에는 막힌 벽이라 동굴 안에서 보면 빔관이 벽 속으로 사라지고, 다발을 타면 벽을 뚫고 지나갔다)
    const none = new THREE.MeshBasicMaterial({ visible: false });
    const box = new THREE.Mesh(new THREE.BoxGeometry(W, Hh, D), [none, none, wall, wall, wall, wall]);
    box.position.set(0, Hh / 2 - 0.0, cz + 1.5);
    this.group.add(box);
    {
      const zc = cz + 1.5;
      // 터널 단면: 빔 바깥쪽(남쪽은 −z) 0.55 m, 높이 1.7 m 중심, 반지름 2.4 m 원호 + 바닥
      const tz = cz - 0.55,
        tv = 1.7,
        tr = 2.4;
      const ta0 = -Math.asin(tv / tr);
      const X = (z: number) => -(z - zc); // 벽 평면 좌표 (y 축으로 90° 돌린 뒤 세계 z)
      const shape = new THREE.Shape();
      shape.moveTo(-D / 2, -0.5);
      shape.lineTo(D / 2, -0.5);
      shape.lineTo(D / 2, Hh);
      shape.lineTo(-D / 2, Hh);
      shape.closePath();
      const hole = new THREE.Path();
      const nH = 32;
      for (let i = 0; i <= nH; i++) {
        const a = ta0 + ((Math.PI - 2 * ta0) * i) / nH;
        const px = X(tz + tr * Math.cos(a)),
          py = Math.max(0.01, tv + tr * Math.sin(a));
        if (i === 0) hole.moveTo(px, py);
        else hole.lineTo(px, py);
      }
      hole.closePath();
      shape.holes.push(hole);
      const eg = new THREE.ShapeGeometry(shape);
      // 상자 면과 같은 결: uv 를 면 크기(D × Hh)로 나눈다
      const uvA = eg.attributes.uv as THREE.BufferAttribute;
      for (let i = 0; i < uvA.count; i++) uvA.setXY(i, (uvA.getX(i) + D / 2) / D, uvA.getY(i) / Hh);
      const endWall = wall.clone();
      endWall.side = THREE.DoubleSide;
      this.roofCut(endWall);
      for (const sx of [-1, 1]) {
        const m = new THREE.Mesh(eg, endWall);
        m.rotation.y = Math.PI / 2;
        m.position.set(sx * (W / 2), 0, zc);
        this.group.add(m);
      }
    }
    const fl = this.m.floor.clone();
    fl.map = fl.map!.clone();
    fl.map.repeat.set(8, 6);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, D), fl);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(0, 0.002, cz + 1.5);
    this.group.add(floor);
    // 검출기 받침대
    const base = new THREE.Mesh(new THREE.BoxGeometry(18, 0.5, 9), new THREE.MeshStandardMaterial({ color: 0x3a3f47, metalness: 0.6, roughness: 0.7 }));
    base.position.set(0, 0.25, cz);
    this.group.add(base);
    // 천장 조명 (큰 투광등)
    const lampMat = new THREE.MeshBasicMaterial({ color: 0xfff6e8 });
    for (let i = -2; i <= 2; i++)
      for (const dz of [-6, 6]) {
        const lamp = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.12, 0.6), lampMat);
        lamp.position.set(i * 6, Hh - 0.2, cz + dz);
        this.cavernTop.add(lamp);
      }
    const l1 = new THREE.PointLight(0xfff4e6, 150, 40, 1.4);
    l1.position.set(-6, Hh - 2, cz);
    const l2 = l1.clone();
    l2.position.set(6, Hh - 2, cz);
    this.group.add(l1, l2);
    // 크레인 레일
    for (const dz of [-9.5, 12.5]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(W, 0.6, 0.5), this.m.steel);
      rail.position.set(0, Hh - 2.2, cz + dz - 1.5);
      this.cavernTop.add(rail);
    }
    const crane = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.0, D - 1), new THREE.MeshStandardMaterial({ color: 0xd9a21b, metalness: 0.3, roughness: 0.6 }));
    crane.position.set(-8, Hh - 1.6, cz + 1.5);
    this.cavernTop.add(crane);
    this.group.add(this.cavernTop);
    this.labels.push({ pos: new THREE.Vector3(0, 9.8, cz), text: "검출기 동굴", sub: "남쪽 직선 가운데 · 두 빔이 마주쳐 충돌하는 곳", range: 60 });
  }

  /** 원호 안 쌍극 자석의 s 구간들 */
  dipoleRanges(): { q: number; k: number; a: number; b: number }[] {
    const out: { q: number; k: number; a: number; b: number }[] = [];
    const arcLen = (R * Math.PI) / 2;
    const d = arcLen / DIPOLES_PER_ARC;
    for (let q = 0; q < 4; q++) {
      const s0 = q * QUAD_LEN + L;
      for (let k = 0; k < DIPOLES_PER_ARC; k++) out.push({ q, k, a: s0 + k * d + GAP / 2, b: s0 + (k + 1) * d - GAP / 2 });
    }
    return out;
  }

  private dipoles() {
    const prof = circle(CRYO_R, 40);
    const ends: number[] = [];
    const legs: THREE.Matrix4[] = [];
    for (const r of this.dipoleRanges()) {
      if (r.q === GLASS_ARC_Q && r.k === GLASS_ARC_K) {
        ends.push(r.a, r.b);
        continue;
      }
      const g = extrude(prof, r.a, r.b, 0.8, 1.2, 1.6, true);
      this.group.add(new THREE.Mesh(g, this.m.cryo));
      ends.push(r.a, r.b);
      for (const f of [0.18, 0.5, 0.82]) {
        const s = r.a + (r.b - r.a) * f;
        const p = at(s, 0, (BEAM_Y - CRYO_R) / 2);
        const m = new THREE.Matrix4().makeTranslation(p.x, p.y, p.z);
        legs.push(m);
      }
    }
    // 끝판 (자석 양 끝의 덮개)
    const capGeo = new THREE.CircleGeometry(CRYO_R, 40);
    const capMat = new THREE.MeshStandardMaterial({ color: 0x5c7fd8, metalness: 0.6, roughness: 0.45 });
    for (const s of ends) {
      const o = orbit(s);
      const cap = new THREE.Mesh(capGeo, capMat);
      cap.position.set(o.x, BEAM_Y, o.z);
      cap.lookAt(o.x + o.tx, BEAM_Y, o.z + o.tz);
      this.group.add(cap);
    }
    // 연결부 (벨로즈): 자석 사이 틈에 강철 관 + 주름
    const bel = circle(0.36, 24);
    const arcLen = (R * Math.PI) / 2;
    const d = arcLen / DIPOLES_PER_ARC;
    const ringGeo = new THREE.TorusGeometry(0.38, 0.035, 8, 28);
    const rings: THREE.Matrix4[] = [];
    for (let q = 0; q < 4; q++) {
      for (let k = 0; k <= DIPOLES_PER_ARC; k++) {
        const s = q * QUAD_LEN + L + k * d;
        const a = s - GAP / 2,
          b = s + GAP / 2;
        if (k === 0 || k === DIPOLES_PER_ARC) continue;
        this.group.add(new THREE.Mesh(extrude(bel, a, b, 0.4, 1, 1, true), this.m.steel));
        for (let j = 1; j < 6; j++) {
          const ss = a + (j * GAP) / 6;
          const o = orbit(ss);
          const m4 = new THREE.Matrix4().lookAt(new THREE.Vector3(0, 0, 0), new THREE.Vector3(o.tx, 0, o.tz), new THREE.Vector3(0, 1, 0));
          m4.setPosition(o.x, BEAM_Y, o.z);
          rings.push(m4);
        }
      }
    }
    const ringMesh = new THREE.InstancedMesh(ringGeo, this.m.steel, rings.length);
    rings.forEach((m4, i) => ringMesh.setMatrixAt(i, m4));
    this.group.add(ringMesh);
    // 받침 다리
    const legGeo = new THREE.CylinderGeometry(0.11, 0.16, BEAM_Y - CRYO_R, 12);
    const legMesh = new THREE.InstancedMesh(legGeo, this.m.steel, legs.length);
    legs.forEach((m4, i) => legMesh.setMatrixAt(i, m4));
    this.group.add(legMesh);
    // 원호 쪽 빔관: 자석 사이에서만 보이지만 연속으로 (손실 위치와 맞도록 반지름 0.3)
    this.labels.push({ pos: at(QUAD_LEN * 0 + L + 30, 0, BEAM_Y + 1.2), text: "쌍극 자석 (저온 용기)", sub: "B 가 빔을 휘게 한다 · 장 지수 n = 0.45 로 약하게 모아 준다", range: 26 });
  }

  /** 투명 절개 자석: 겉 유리 용기 안에 금박 단열재 · 철 요크 · 구리 코일 · 유리 빔관이 보인다 */
  private glassDipole() {
    const r = this.dipoleRanges().find((d) => d.q === GLASS_ARC_Q && d.k === GLASS_ARC_K)!;
    const { a, b } = r;
    // 겉 용기: 유리
    const vessel = new THREE.Mesh(extrude(circle(CRYO_R, 48), a, b, 0.5, 1, 1, true), this.glass(0xeaf4ff, 0.06));
    vessel.renderOrder = 5;
    this.group.add(vessel);
    // 안쪽 층들은 위쪽 반을 잘라 낸 모양 (카메라는 바깥·위에서 본다)
    const cutFrom = 1.75,
      cutTo = Math.PI * 2 - 0.1; // 남기는 각 → 바깥쪽 위 (각 −0.1 ~ 1.75) 가 열린다
    const mliMat = this.m.mli.clone();
    mliMat.side = THREE.DoubleSide;
    const mli = new THREE.Mesh(extrude(circle(0.53, 40, 0, BEAM_Y, cutFrom, cutTo), a, b, 0.5, 0.6, 0.6), mliMat);
    this.group.add(mli);
    const yokeMat = new THREE.MeshStandardMaterial({ color: 0x3b3f46, metalness: 0.85, roughness: 0.42, side: THREE.DoubleSide });
    const yoke = new THREE.Mesh(extrude(circle(0.46, 40, 0, BEAM_Y, cutFrom - 0.15, cutTo + 0.06), a + 0.3, b - 0.3, 0.5), yokeMat);
    this.group.add(yoke);
    // 요크 단면 (두께 보이게)
    const yokeIn = new THREE.Mesh(extrude(circle(0.4, 40, 0, BEAM_Y, cutFrom - 0.15, cutTo + 0.06), a + 0.3, b - 0.3, 0.5), yokeMat);
    this.group.add(yokeIn);
    // 구리 코일: 빔관 위·아래 블록 (쌍극 장을 만드는 cos θ 배치를 흉내)
    const copper = this.m.copper.clone();
    copper.side = THREE.DoubleSide;
    for (const [c0, c1] of [
      [0.25, 1.15],
      [1.99, 2.89],
      [-1.15, -0.25],
      [-2.89, -1.99],
    ]) {
      const outer = circle(0.385, 14, 0, BEAM_Y, c0, c1);
      const inner = circle(0.315, 14, 0, BEAM_Y, c1, c0);
      const prof = [...outer, ...inner, outer[0]] as [number, number][];
      this.group.add(new THREE.Mesh(extrude(prof, a + 0.15, b - 0.15, 0.5, 0.25, 0.5), copper));
    }
    // 빔관 (유리)
    const pipe = new THREE.Mesh(extrude(circle(PIPE_R_ARC, 40), a - 0.8, b + 0.8, 0.5, 1, 1, true), this.glass(0xf2f8ff, 0.02));
    pipe.renderOrder = 6;
    this.group.add(pipe);
    // 자기장 화살표 (위쪽): 같은 B 가 반대로 도는 반입자도 같은 쪽으로 휘게 한다
    const cone = new THREE.ConeGeometry(0.035, 0.12, 10);
    cone.translate(0, 0.06, 0);
    const shaft = new THREE.CylinderGeometry(0.01, 0.01, 0.34, 6);
    shaft.translate(0, -0.17, 0);
    const arrowGeo = mergeGeoms([cone, shaft]);
    const arrowMat = new THREE.MeshBasicMaterial({ color: 0x7af0ff, transparent: true, opacity: 0.85 });
    const n = 40;
    const arrows = new THREE.InstancedMesh(arrowGeo, arrowMat, n);
    for (let i = 0; i < n; i++) {
      const s = a + ((b - a) * (i + 0.5)) / (n / 2);
      const u = i % 2 ? -0.16 : 0.16;
      const p = at(a + ((b - a) * ((i >> 1) + 0.5)) / (n / 2), u, BEAM_Y + 0.02);
      void s;
      arrows.setMatrixAt(i, new THREE.Matrix4().makeTranslation(p.x, p.y, p.z));
    }
    this.fieldArrows = arrows;
    this.group.add(arrows);
    const mid = (a + b) / 2;
    this.labels.push({ pos: at(mid, 0, BEAM_Y + 1.25), text: "투명 절개 쌍극 자석", sub: "유리 용기 · 금박 단열재(MLI) · 철 요크 · 구리 코일 · 유리 빔관", range: 22 });
    this.labels.push({ pos: at(mid + 3, -0.15, BEAM_Y + 0.55), text: "자기장 B ↑", sub: "F = q v × B 가 빔을 고리 안쪽으로", range: 9 });
  }

  private straights() {
    const steel = this.m.steel;
    const pipeProf = circle(PIPE_R_STR, 36);
    const flangeGeo = new THREE.TorusGeometry(PIPE_R_STR + 0.03, 0.05, 10, 36);
    for (let q = 0; q < 4; q++) {
      const s0 = q * QUAD_LEN,
        s1 = s0 + L;
      const mid = s0 + H;
      // 원호의 빔관과 이어지게 직선 끝은 자석 끝까지 (원호 쪽 첫 자석 시작 GAP/2)
      const ext0 = s0 - GAP / 2 - 0.2,
        ext1 = s1 + GAP / 2 + 0.2;
      if (q === 0) {
        // 검출기 동굴 바깥 부분만 강철
        for (const [a, b] of outsideCavern(ext0, ext1)) this.group.add(new THREE.Mesh(extrude(pipeProf, a, b, 1, 1, 1, true), steel));
        // 동굴 안: 가는 베릴륨 관
        const be = new THREE.MeshStandardMaterial({ color: 0xb8c0c8, metalness: 0.8, roughness: 0.25 });
        const bePipe = new THREE.Mesh(extrude(circle(0.06, 24), S_IP - CAVERN_HALF, S_IP + CAVERN_HALF, 1, 1, 1, true), be);
        this.group.add(bePipe);
        this.cavernPipes.push(bePipe);
        // 동굴 벽에서 굵은 관이 가늘어지는 깔때기
        for (const sgn of [-1, 1]) {
          const sA = S_IP + sgn * CAVERN_HALF;
          const sB = S_IP + sgn * (CAVERN_HALF - 3.5);
          const n = 10;
          for (let i = 0; i < n; i++) {
            const f0 = i / n,
              f1 = (i + 1) / n;
            const r0 = PIPE_R_STR + (0.06 - PIPE_R_STR) * f0;
            const r1 = PIPE_R_STR + (0.06 - PIPE_R_STR) * f1;
            const g = extrude(circle((r0 + r1) / 2, 24), Math.min(sA + (sB - sA) * f0, sA + (sB - sA) * f1), Math.max(sA + (sB - sA) * f0, sA + (sB - sA) * f1), 1, 1, 1, true);
            const funnel = new THREE.Mesh(g, steel);
            this.group.add(funnel);
            this.cavernPipes.push(funnel);
          }
        }
        continue;
      }
      const sRF = S_RF[q - 1];
      if (q === 1) {
        // 동쪽: 유리 관찰 구간 (공동 양옆)
        const g1 = new THREE.Mesh(extrude(pipeProf, ext0, sRF - RF_HALF - 0.6, 0.5, 1, 1, true), this.glass());
        const g2 = new THREE.Mesh(extrude(pipeProf, sRF + RF_HALF + 0.6, ext1, 0.5, 1, 1, true), this.glass());
        g1.renderOrder = g2.renderOrder = 6;
        this.group.add(g1, g2);
        // 유리관 받침 (투명 구간을 가리지 않게 가는 고리)
        for (const s of [ext0 + 4, ext0 + 10, sRF - 6, sRF + 6, ext1 - 10, ext1 - 4]) {
          const o = orbit(s);
          const ring = new THREE.Mesh(flangeGeo, steel);
          ring.position.set(o.x, BEAM_Y, o.z);
          ring.lookAt(o.x + o.tx, BEAM_Y, o.z + o.tz);
          this.group.add(ring);
          const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.08, BEAM_Y - PIPE_R_STR - 0.05, 10), steel);
          leg.position.set(o.x, (BEAM_Y - PIPE_R_STR - 0.05) / 2, o.z);
          this.group.add(leg);
        }
        this.labels.push({ pos: at(sRF - 9, 0, BEAM_Y + 1.0), text: "유리 관찰 구간", sub: "굴절률 1.5 유리관 · 다발이 지나가며 벽을 밝힌다", range: 24 });
      } else {
        this.group.add(new THREE.Mesh(extrude(pipeProf, ext0, sRF - RF_HALF - 0.6, 1, 1, 1, true), steel));
        this.group.add(new THREE.Mesh(extrude(pipeProf, sRF + RF_HALF + 0.6, ext1, 1, 1, 1, true), steel));
      }
      // 빔 위치 감시기(BPM): 직선마다 둘
      for (const s of [mid - 12, mid + 12]) {
        const o = orbit(s);
        const bpm = new THREE.Mesh(new THREE.CylinderGeometry(PIPE_R_STR + 0.08, PIPE_R_STR + 0.08, 0.3, 28, 1, true), steel);
        bpm.position.set(o.x, BEAM_Y, o.z);
        bpm.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(o.tx, 0, o.tz));
        this.group.add(bpm);
      }
      this.cavity(sRF, q === 2);
    }
  }

  /** 초전도 RF 공동 (타원 셀 4개, 구리) — north 는 저온 용기 절개 */
  private cavity(sMid: number, cryomodule: boolean) {
    const o = orbit(sMid);
    const cells = 4,
      cellLen = (2 * RF_HALF) / cells;
    const pts: THREE.Vector2[] = [];
    const n = 120;
    for (let i = 0; i <= n; i++) {
      const z = -RF_HALF - 0.4 + ((2 * RF_HALF + 0.8) * i) / n;
      let r = PIPE_R_STR + 0.01;
      if (Math.abs(z) <= RF_HALF) {
        const u = (z + RF_HALF) / cellLen;
        r = PIPE_R_STR + 0.02 + 0.42 * Math.pow(Math.sin(Math.PI * u), 2);
      }
      pts.push(new THREE.Vector2(r, z));
    }
    const geo = new THREE.LatheGeometry(pts, 48);
    const copper = this.m.copper.clone();
    copper.side = THREE.DoubleSide;
    // 셀 바깥 반쪽을 잘라 안이 보이게 (위쪽 바깥)
    const mesh = new THREE.Mesh(geo, copper);
    mesh.position.set(o.x, BEAM_Y, o.z);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(o.tx, 0, o.tz));
    this.group.add(mesh);
    // 공동 안의 가속 전기장 빛 (RF 위상에 따라 밝기가 출렁임)
    const glow = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, 2 * RF_HALF, 24, 1, true),
      new THREE.MeshBasicMaterial({ color: 0xff9a50, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }),
    );
    glow.position.copy(mesh.position);
    glow.quaternion.copy(mesh.quaternion);
    this.group.add(glow);
    this.rfGlow.push(glow);
    // 도파관 (출력 결합기 → 천장)
    const wg = new THREE.Mesh(new THREE.BoxGeometry(0.42, 2.1, 0.22), this.m.steel);
    const p = at(sMid - 1.2, -0.2, BEAM_Y + 1.3);
    wg.position.copy(p);
    this.group.add(wg);
    const wg2 = wg.clone();
    wg2.position.copy(at(sMid + 1.2, -0.2, BEAM_Y + 1.3));
    this.group.add(wg2);
    if (cryomodule) {
      // 저온 용기: 바깥 쪽 위가 잘린 강철 원통
      const tank = new THREE.Mesh(extrude(circle(0.95, 48, 0, BEAM_Y, -Math.PI * 0.55, Math.PI * 1.1), sMid - RF_HALF - 0.7, sMid + RF_HALF + 0.7, 0.4, 2, 2), (() => {
        const m = this.m.steel.clone();
        m.side = THREE.DoubleSide;
        return m;
      })());
      this.group.add(tank);
      for (const sgn of [-1, 1]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(0.3, BEAM_Y - 0.95 + 0.1, 1.4), this.m.steel);
        const lp = at(sMid + sgn * 1.6, 0, (BEAM_Y - 0.95) / 2);
        leg.position.copy(lp);
        leg.lookAt(lp.x + o.tx, lp.y, lp.z + o.tz);
        this.group.add(leg);
      }
    } else {
      for (const sgn of [-1, 1]) {
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.09, BEAM_Y - 0.6, 10), this.m.steel);
        leg.position.copy(at(sMid + sgn * 1.4, 0, (BEAM_Y - 0.6) / 2));
        this.group.add(leg);
      }
    }
    this.labels.push({
      pos: at(sMid, 0, BEAM_Y + (cryomodule ? 1.6 : 1.3)),
      text: "RF 가속 공동",
      sub: "E = (V/ℓ) sin φ · 다발이 올 때마다 에너지를 준다 (위상 안정성)",
      range: 22,
    });
  }

  private cables() {
    // 안쪽 벽의 케이블 받침대 + 케이블 다발 (터널 전체)
    const tray: [number, number][] = [
      [-1.3, 2.62],
      [-0.55, 2.62],
    ];
    const lip: [number, number][] = [
      [-0.55, 2.62],
      [-0.55, 2.7],
    ];
    const cableCols = [0x151515, 0xd2691e, 0x1f4fa0, 0x202020, 0x8a1c1c];
    for (const [a, b] of outsideCavern(S_IP + CAVERN_HALF, S_IP - CAVERN_HALF + CIRC)) {
      this.group.add(new THREE.Mesh(extrude(tray, a, b, 2, 1, 1), this.m.grate));
      this.group.add(new THREE.Mesh(extrude(lip, a, b, 2, 1, 1), this.m.steel));
      cableCols.forEach((c, i) => {
        const prof = circle(0.035 + (i % 2) * 0.012, 6, -1.2 + i * 0.13, 2.67 + (i % 2) * 0.02);
        const mat = new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0.0 });
        this.group.add(new THREE.Mesh(extrude(prof, a, b, 2, 1, 1, true), mat));
      });
      // 헬륨 배관 (바깥쪽 벽 아래, 은색 큰 관)
      this.group.add(new THREE.Mesh(extrude(circle(0.16, 16, 2.1, 0.75), a, b, 1.5, 1, 4, true), this.m.steel));
    }
  }

  private lights() {
    // 터널 천장 형광등 (발광체만 — 실제 조명은 카메라 근처 점광원 + HDRI)
    const lampGeo = new THREE.BoxGeometry(0.16, 0.06, 1.6);
    const lampMat = new THREE.MeshBasicMaterial({ color: 0xf6f2ff });
    const ms: THREE.Matrix4[] = [];
    const c0 = S_IP + CAVERN_HALF,
      c1 = S_IP - CAVERN_HALF + CIRC;
    for (let s = c0 + 2; s < c1 - 2; s += 6) {
      const o = orbit(s);
      const p = at(s, 0.55, 4.02);
      const m4 = new THREE.Matrix4().lookAt(new THREE.Vector3(), new THREE.Vector3(o.tx, 0, o.tz), new THREE.Vector3(0, 1, 0));
      m4.setPosition(p);
      ms.push(m4);
    }
    const inst = new THREE.InstancedMesh(lampGeo, lampMat, ms.length);
    ms.forEach((m4, i) => inst.setMatrixAt(i, m4));
    this.group.add(inst);
  }

  update(t: number, rfPhase: number) {
    this.glassUniforms.uTime.value = t;
    for (const g of this.rfGlow) (g.material as THREE.MeshBasicMaterial).opacity = 0.05 + 0.12 * Math.max(0, Math.sin(rfPhase));
  }
}

function mergeGeoms(gs: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const pos: number[] = [];
  const nor: number[] = [];
  for (const g0 of gs) {
    const g = g0.index ? g0.toNonIndexed() : g0;
    pos.push(...(g.getAttribute("position").array as Float32Array));
    nor.push(...(g.getAttribute("normal").array as Float32Array));
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  out.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  return out;
}
