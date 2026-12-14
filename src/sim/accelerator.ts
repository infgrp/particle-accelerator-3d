// 가속기 운전 — 워커 풀 + 자기장 램프 프로그램 + RF 위상 제어 루프 + 충돌 시각
import { CIRC, MACHINES, Machine, MachineId, S_IP, bFor, pOf, u0, FIELD_INDEX, R } from "./geometry";
import type { Chunk } from "./physics.worker";

export const DT = 0.25; // 적분 간격 [m] (= c·Δt)
const H_RF = 4; // RF 고조파 수 = 빔 하나의 다발 수

export interface Params {
  machine: MachineId;
  eTarget: number; // 목표 에너지 [GeV]
  autoRamp: boolean;
  rampRate: number; // 바퀴당 에너지 증가 비율 (0.002 = 0.2 %)
  vScale: number; // RF 전압 배율 (프로그램 대비)
  rfOn: boolean;
  bError: number; // 자기장 어긋남 비율 (0.001 = 0.1 %)
  turnsPerSec: number;
  perBunch: number;
  quantum: number; // 양자 요동 배율
  collide: boolean;
  eventEvery: number; // 다발 교차 몇 번마다 사건 하나를 보여 줄지
  turbo: boolean;
}

export const defaultParams = (id: MachineId = "tevatron"): Params => ({
  machine: id,
  eTarget: MACHINES[id].eTop,
  autoRamp: true,
  rampRate: 0.002,
  vScale: 1,
  rfOn: true,
  bError: 0,
  turnsPerSec: 0.35,
  perBunch: 500,
  quantum: 0.15,
  collide: true,
  eventEvery: 2,
  turbo: false,
});

export interface Stats {
  E: number;
  p: number;
  B: number;
  gamma: number;
  beta: number;
  phiS: number; // [rad]
  sinPhi: number;
  K: number; // 시간 압축 (화면 1바퀴 = 실제 K바퀴만큼의 에너지 변화)
  vEff: number;
  u0: number; // 실제 바퀴당 복사 손실
  turns: number;
  alive: number;
  total: number;
  lostRecent: number;
  ramping: boolean;
  canKeepUp: boolean;
  fRevReal: number; // 실제 회전 주파수 [Hz]
  history: { turn: number; E: number; B: number; u0: number; alive: number; phi: number }[];
}

interface WorkerSlot {
  w: Worker;
  bunches: number[]; // 맡은 다발 번호 (전역)
  count: number;
  ready: boolean;
}

export type CrossingListener = (crossing: number) => void;

export class Accelerator {
  params: Params;
  m: Machine;
  slots: WorkerSlot[] = [];
  positions: Float32Array = new Float32Array(0); // 전체 입자: x, y, z, δ
  emits: Float32Array[] = [];
  nb = H_RF;
  total = 0;
  E = 0;
  B = 0;
  phase = 0;
  t = 0;
  busy = false;
  seq = 0;
  stats: Stats;
  lostTotal = 0;
  private lostWindow: number[] = [];
  private crossing = 0;
  onCrossing: CrossingListener | null = null;
  paused = false;
  private bytes: ArrayBuffer | null = null;
  private turnsAcc = 0;
  private lastHist = -1;
  /** 다발 순서: 0..nb-1 = 빔 1, nb..2nb-1 = 빔 2. 전역 다발 b 의 입자는 positions 의 [b·perBunch, (b+1)·perBunch) */

  constructor(params: Params) {
    this.params = params;
    this.m = MACHINES[params.machine];
    this.stats = this.blankStats();
  }

  private blankStats(): Stats {
    return {
      E: 0, p: 0, B: 0, gamma: 1, beta: 0, phiS: Math.PI, sinPhi: 0, K: 1, vEff: 0, u0: 0, turns: 0,
      alive: 0, total: 0, lostRecent: 0, ramping: false, canKeepUp: true, fRevReal: 0, history: [],
    };
  }

  async init(nWorkers: number) {
    const res = await fetch(new URL("wasm/accel_core.wasm", document.baseURI).href);
    this.bytes = await res.arrayBuffer();
    const ready: Promise<void>[] = [];
    for (let i = 0; i < nWorkers; i++) {
      const w = new Worker(new URL("./physics.worker.ts", import.meta.url), { type: "module" });
      const slot: WorkerSlot = { w, bunches: [], count: 0, ready: false };
      this.slots.push(slot);
      ready.push(
        new Promise((resolve) => {
          const h = (e: MessageEvent) => {
            if (e.data.type === "ready") {
              slot.ready = true;
              w.removeEventListener("message", h);
              resolve();
            }
          };
          w.addEventListener("message", h);
        }),
      );
      w.postMessage({ type: "init", bytes: this.bytes.slice(0), seed: 1234567 + i * 7919, id: i });
    }
    await Promise.all(ready);
  }

  resetting = false;
  private async idle() {
    while (this.busy) await new Promise((r) => setTimeout(r, 5));
  }

  /** 주입: 다발을 새로 만들고 에너지를 주입 에너지로 */
  async inject(params?: Partial<Params>, keepLock = false) {
    this.resetting = true;
    await this.idle();
    if (params) Object.assign(this.params, params);
    this.m = MACHINES[this.params.machine];
    const m = this.m;
    this.E = m.eInj;
    this.t = 0;
    this.phase = 0;
    this.crossing = 0;
    this.lostTotal = 0;
    this.lostWindow = [];
    this.turnsAcc = 0;
    this.lastHist = -1;
    this.stats = this.blankStats();
    const p0 = pOf(this.E, m.mass);
    this.B = bFor(m, p0);
    const nb = this.nb;
    const per = this.params.perBunch;
    this.total = 2 * nb * per;
    this.positions = new Float32Array(this.total * 4);
    const W = this.slots.length;
    this.slots.forEach((s) => ((s.bunches = []), (s.count = 0)));
    for (let b = 0; b < 2 * nb; b++) this.slots[b % W].bunches.push(b);
    const qSign = 1;
    const species = [
      { q: qSign, m: m.mass, cg: m.cgamma },
      { q: -qSign, m: m.mass, cg: m.cgamma },
    ];
    const lattice = { ka: 0, kq: 0, kq2: 0, kn: -FIELD_INDEX / (R * R), apArc: 0.3, apStr: 0.35, rho: m.rho };
    const jobs = this.slots.map(
      (s) =>
        new Promise<void>((resolve) => {
          const bunches = s.bunches.map((b, k) => {
            const beam2 = b >= nb;
            const j = b % nb;
            const ds = (j * CIRC) / nb;
            return {
              start: k * per,
              count: per,
              sp: beam2 ? 1 : 0,
              s0: beam2 ? S_IP - ds : S_IP + ds,
              dir: beam2 ? -1 : 1,
              sx: 0.012,
              sxp: 1.5e-4,
              ss: m.bunchSigmaS,
              sd: 1.5e-4,
              p0,
            };
          });
          s.count = bunches.length * per;
          const h = (e: MessageEvent) => {
            if (e.data.type === "setup") {
              s.w.removeEventListener("message", h);
              this.scatter(s, e.data.out);
              resolve();
            }
          };
          s.w.addEventListener("message", h);
          s.w.postMessage({ type: "setup", lattice, species, bunches });
        }),
    );
    await Promise.all(jobs);
    this.updateStats(0, 0);
    if (!keepLock) this.resetting = false;
  }

  private scatter(s: WorkerSlot, out: Float32Array) {
    const per = this.params.perBunch;
    s.bunches.forEach((b, k) => {
      this.positions.set(out.subarray(k * per * 4, (k + 1) * per * 4), b * per * 4);
    });
  }

  /** 현재 에너지에서의 RF 프로그램: V_eff = 0.004·E·배율 (화면), 시간 압축 K = V_eff / V_실제 */
  vEff(E: number) {
    return this.params.rfOn ? 0.004 * E * this.params.vScale : 0;
  }

  /** 한 프레임 진행. dtFrame [s] */
  frame(dtFrame: number) {
    if (this.busy || this.paused || this.resetting || this.slots.length === 0) return;
    const m = this.m;
    const P = this.params;
    const per = this.params.perBunch;
    const budget = (P.turbo ? 9e6 : 3.5e6) / Math.max(1, this.aliveCount());
    const turnsWanted = (P.turbo ? Math.max(P.turnsPerSec, 12) : P.turnsPerSec) * Math.min(dtFrame, 0.1);
    let steps = Math.max(1, Math.round((turnsWanted * CIRC) / DT));
    steps = Math.min(steps, Math.max(8, Math.floor(budget)));
    const chunkMax = Math.round(CIRC / DT / 20);
    const chunks: Chunk[] = [];
    let left = steps;
    let E = this.E;
    let phase = this.phase;
    let t = this.t;
    let need = 0,
      phiS = Math.PI,
      K = 1,
      v = 0;
    while (left > 0) {
      const n = Math.min(left, chunkMax);
      const frac = (n * DT) / CIRC; // 이번 덩어리의 바퀴 수
      const target = P.eTarget;
      const ramp = P.autoRamp ? Math.sign(target - E) * Math.min(P.rampRate * E, Math.abs(target - E) / Math.max(frac, 1e-9)) : 0;
      v = this.vEff(E);
      K = v > 0 ? v / m.vReal : 0;
      const loss = K * u0(m, E);
      need = ramp + loss; // 바퀴당 필요한 에너지
      const sinPhi = v > 0 ? need / v : 2;
      // 전이 에너지 위(γ > γ_t ≈ 0.8): 안정 위상은 π − asin(...)
      phiS = sinPhi >= 1 ? Math.PI / 2 : sinPhi <= -1 ? (3 * Math.PI) / 2 : Math.PI - Math.asin(sinPhi);
      E = Math.max(m.mass * 1.0001, E + ramp * frac);
      const p = pOf(E, m.mass);
      const b0 = bFor(m, p) * (1 + P.bError);
      const betaS = p / E;
      chunks.push({ n, dt: DT, b0, v, h: H_RF, betaS, srK: K, quantum: P.quantum, emitK: m.id === "lep" ? 60 : 0, phiS, phase, t });
      phase = (phase + ((H_RF * 2 * Math.PI * betaS) / CIRC) * n * DT) % (2 * Math.PI);
      t += n * DT;
      left -= n;
    }
    this.busy = true;
    const seq = ++this.seq;
    let pending = this.slots.length;
    let lost = 0;
    const emits: Float32Array[] = [];
    for (const s of this.slots) {
      const h = (e: MessageEvent) => {
        if (e.data.type !== "step" || e.data.seq !== seq) return;
        s.w.removeEventListener("message", h);
        this.scatter(s, e.data.out);
        lost += e.data.lost;
        if (e.data.emit.length) emits.push(e.data.emit);
        if (--pending === 0) {
          const before = this.t;
          this.E = E;
          this.B = bFor(m, pOf(E, m.mass)) * (1 + P.bError);
          this.phase = phase;
          this.t = t;
          this.emits = emits;
          const newLost = lost - this.lostTotal;
          this.lostTotal = lost;
          this.busy = false;
          this.updateStats(newLost, steps, { phiS, K, v, need });
          this.checkCrossings(before, t, pOf(E, m.mass) / E);
        }
      };
      s.w.addEventListener("message", h);
      s.w.postMessage({ type: "step", chunks, seq });
    }
    void per;
  }

  private checkCrossings(t0: number, t1: number, beta: number) {
    // 다발 교차: 빔 1 의 다발과 빔 2 의 다발이 검출기(IP)에서 만나는 순간 = β t 가 C/nb 의 정수배
    const spacing = CIRC / this.nb;
    const c0 = Math.floor((beta * t0) / spacing);
    const c1 = Math.floor((beta * t1) / spacing);
    for (let c = c0 + 1; c <= c1; c++) {
      this.crossing = c;
      this.onCrossing?.(c);
    }
  }

  aliveCount() {
    let n = 0;
    const a = this.positions;
    for (let i = 3; i < a.length; i += 4) if (a[i] > -5) n++;
    return n;
  }

  /** 다발 b 의 살아 있는 입자 수와 무게 중심 */
  bunchCentroid(b: number): { n: number; x: number; y: number; z: number } {
    const per = this.params.perBunch;
    const a = this.positions;
    let n = 0,
      x = 0,
      y = 0,
      z = 0;
    for (let i = b * per; i < (b + 1) * per; i++) {
      if (a[i * 4 + 3] <= -5) continue;
      n++;
      x += a[i * 4];
      y += a[i * 4 + 1];
      z += a[i * 4 + 2];
    }
    return n ? { n, x: x / n, y: y / n, z: z / n } : { n: 0, x: 0, y: 0, z: 0 };
  }

  private updateStats(newLost: number, steps: number, rf?: { phiS: number; K: number; v: number; need: number }) {
    const m = this.m;
    const p = pOf(this.E, m.mass);
    const st = this.stats;
    st.E = this.E;
    st.p = p;
    st.B = this.B;
    st.gamma = this.E / m.mass;
    st.beta = p / this.E;
    st.turns = this.t / CIRC;
    st.alive = this.aliveCount();
    st.total = this.total;
    st.u0 = u0(m, this.E);
    st.fRevReal = (st.beta * 299792458) / m.circReal;
    if (rf) {
      st.phiS = rf.phiS;
      st.K = rf.K;
      st.vEff = rf.v;
      st.sinPhi = rf.v > 0 ? rf.need / rf.v : Infinity;
      st.canKeepUp = rf.v > 0 ? rf.need <= rf.v : Math.abs(rf.need) < 1e-12;
    }
    st.ramping = this.params.autoRamp && Math.abs(this.params.eTarget - this.E) > 1e-6 * this.E;
    this.lostWindow.push(newLost);
    if (this.lostWindow.length > 60) this.lostWindow.shift();
    st.lostRecent = this.lostWindow.reduce((a, b) => a + b, 0);
    this.turnsAcc += (steps * DT) / CIRC;
    const turnInt = Math.floor(st.turns * 2);
    if (turnInt !== this.lastHist) {
      this.lastHist = turnInt;
      st.history.push({ turn: st.turns, E: this.E, B: this.B, u0: st.u0, alive: st.alive, phi: st.phiS });
      if (st.history.length > 2400) st.history.splice(0, st.history.length - 2400);
    }
  }

  /** 검출기 궤적 계산 (워커 0 사용) */
  trace(particles: number[][], opts: { bsol: number; rsol: number; ironIn: number; ironOut: number; ds: number }): Promise<Float32Array[]> {
    const s = this.slots[0];
    const id = Math.random();
    return new Promise((resolve) => {
      const h = (e: MessageEvent) => {
        if (e.data.type === "trace" && e.data.id === id) {
          s.w.removeEventListener("message", h);
          resolve(e.data.res);
        }
      };
      s.w.addEventListener("message", h);
      s.w.postMessage({ type: "trace", id, particles, ...opts });
    });
  }

  /** 램프를 건너뛰어 목표 에너지에서 새로 주입 (긴 램프를 기다리지 않을 때) */
  async jumpToTarget() {
    const target = this.params.eTarget;
    await this.inject(undefined, true);
    const m = this.m;
    const p0 = pOf(target, m.mass);
    this.E = target;
    this.B = bFor(m, p0);
    // 워커에 같은 다발을 목표 운동량으로 다시 만든다
    const nb = this.nb,
      per = this.params.perBunch;
    const species = [
      { q: 1, m: m.mass, cg: m.cgamma },
      { q: -1, m: m.mass, cg: m.cgamma },
    ];
    const lattice = { ka: 0, kq: 0, kq2: 0, kn: -FIELD_INDEX / (R * R), apArc: 0.3, apStr: 0.35, rho: m.rho };
    await Promise.all(
      this.slots.map(
        (s) =>
          new Promise<void>((resolve) => {
            const bunches = s.bunches.map((b, k) => {
              const beam2 = b >= nb;
              const ds = ((b % nb) * CIRC) / nb;
              return { start: k * per, count: per, sp: beam2 ? 1 : 0, s0: beam2 ? S_IP - ds : S_IP + ds, dir: beam2 ? -1 : 1, sx: 0.012, sxp: 1.5e-4, ss: m.bunchSigmaS, sd: 1.5e-4, p0 };
            });
            const h = (e: MessageEvent) => {
              if (e.data.type === "setup") {
                s.w.removeEventListener("message", h);
                this.scatter(s, e.data.out);
                resolve();
              }
            };
            s.w.addEventListener("message", h);
            s.w.postMessage({ type: "setup", lattice, species, bunches });
          }),
      ),
    );
    this.stats.history = [];
    this.updateStats(0, 0);
    this.resetting = false;
  }
}
