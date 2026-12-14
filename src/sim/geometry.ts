// 고리 기하 — core/src/lib.rs 와 같은 값·같은 식
// 원호 4개(R = 60 m, 약한 집속 장 지수 n = 0.45) + 직선 4개(L = 36 m)
// 좌표: 화면 x–z 가 고리 평면, y 가 위. 빔 높이 BEAM_Y 만큼 띄워 그린다(물리 코어는 y = 0 평면).

export const R = 60;
export const L = 36;
export const H = L / 2;
export const QUAD_LEN = L + (R * Math.PI) / 2;
export const CIRC = 4 * QUAD_LEN;
export const BEAM_Y = 1.25; // 바닥에서 빔까지 [m]
export const FIELD_INDEX = 0.45;
export const RF_HALF = 2.0;

export const S_IP = H; // 검출기 = 남쪽 직선 가운데
export const S_RF = [H + QUAD_LEN, H + 2 * QUAD_LEN, H + 3 * QUAD_LEN]; // 동·북·서 직선 가운데

export interface OrbitPoint {
  x: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  arc: boolean;
  quad: number;
  local: number; // 사분면 안 거리
}

function rot(q: number, x: number, z: number): [number, number] {
  let a = x,
    b = z;
  for (let i = 0; i < ((q % 4) + 4) % 4; i++) {
    const t = a;
    a = -b;
    b = t;
  }
  return [a, b];
}

/** s(0..C) → 설계 궤도 점. 빔 1 진행 방향 접선, 바깥 법선 */
export function orbit(sIn: number): OrbitPoint {
  const s = ((sIn % CIRC) + CIRC) % CIRC;
  const q = Math.min(3, Math.floor(s / QUAD_LEN));
  const sl = s - q * QUAD_LEN;
  let px: number, pz: number, tx: number, tz: number, nx: number, nz: number;
  const arc = sl >= L;
  if (!arc) {
    px = -H + sl;
    pz = -H - R;
    tx = 1;
    tz = 0;
    nx = 0;
    nz = -1;
  } else {
    const a = -Math.PI / 2 + (sl - L) / R;
    px = H + R * Math.cos(a);
    pz = -H + R * Math.sin(a);
    tx = -Math.sin(a);
    tz = Math.cos(a);
    nx = Math.cos(a);
    nz = Math.sin(a);
  }
  [px, pz] = rot(q, px, pz);
  [tx, tz] = rot(q, tx, tz);
  [nx, nz] = rot(q, nx, nz);
  return { x: px, z: pz, tx, tz, nx, nz, arc, quad: q, local: sl };
}

/** 점(x,z)에서 가장 가까운 설계 궤도 위치 s 와 바깥 거리 */
export function project(x: number, z: number): { s: number; xo: number } {
  const ax = Math.abs(x),
    az = Math.abs(z);
  if (ax <= H && z < -H) return { s: x + H, xo: -z - (H + R) };
  if (az <= H && x > H) return { s: QUAD_LEN + z + H, xo: x - (H + R) };
  if (ax <= H && z > H) return { s: 2 * QUAD_LEN - x + H, xo: z - (H + R) };
  if (az <= H && x < -H) return { s: 3 * QUAD_LEN - z + H, xo: -x - (H + R) };
  const cx = x > 0 ? H : -H,
    cz = z > 0 ? H : -H;
  const dx = x - cx,
    dz = z - cz;
  const r = Math.hypot(dx, dz);
  const q = x > 0 ? (z > 0 ? 1 : 0) : z > 0 ? 2 : 3;
  const start = [-Math.PI / 2, 0, Math.PI / 2, Math.PI][q];
  let th = Math.atan2(dz, dx) - start;
  th = ((th % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  return { s: q * QUAD_LEN + L + th * R, xo: r - R };
}

// ── 실제 장치 ──
export type MachineId = "tevatron" | "lep";

export interface Machine {
  id: MachineId;
  name: string;
  short: string;
  beam1: string;
  beam2: string;
  mass: number; // GeV
  rho: number; // 실제 굽힘 반지름 [m]
  circReal: number; // 실제 둘레 [m]
  eInj: number; // 주입 에너지 [GeV]
  eTop: number; // 최고 에너지 [GeV]
  eMax: number; // 손잡이 최댓값
  vReal: number; // 실제 RF 전압 [GV]
  cgamma: number; // C_γ [m/GeV³]
  eventsUrl: string;
  bunchSigmaS: number;
}

const CG_E = 8.846e-5;
const ME = 0.000510999;
const MP = 0.938272;

export const MACHINES: Record<MachineId, Machine> = {
  tevatron: {
    id: "tevatron",
    name: "양성자–반양성자 충돌기 (테바트론 방식)",
    short: "p p̄",
    beam1: "양성자 p",
    beam2: "반양성자 p̄",
    mass: MP,
    rho: 754.3,
    circReal: 6283,
    eInj: 150,
    eTop: 980,
    eMax: 1000,
    vReal: 0.0012,
    cgamma: CG_E * Math.pow(ME / MP, 4),
    eventsUrl: "data/events_pp.json",
    bunchSigmaS: 0.5,
  },
  lep: {
    id: "lep",
    name: "전자–양전자 충돌기 (LEP 방식)",
    short: "e⁺ e⁻",
    beam1: "양전자 e⁺",
    beam2: "전자 e⁻",
    mass: ME,
    rho: 3026.4,
    circReal: 26659,
    eInj: 22,
    eTop: 45.6,
    eMax: 115,
    vReal: 3.63,
    cgamma: CG_E,
    eventsUrl: "data/events_ee.json",
    bunchSigmaS: 0.4,
  },
};

export const CQ = 0.299792458;

/** 설계 운동량 p [GeV] 에 맞는 쌍극 자기장 [T] (실제 장치) */
export function bFor(m: Machine, p: number) {
  return p / (CQ * m.rho);
}
export function pOf(E: number, mass: number) {
  return Math.sqrt(Math.max(E * E - mass * mass, 0));
}
/** 바퀴당 싱크로트론 복사 손실 U0 [GeV] (실제) */
export function u0(m: Machine, E: number) {
  return (m.cgamma * Math.pow(E, 4)) / m.rho;
}
