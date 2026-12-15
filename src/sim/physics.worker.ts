/// <reference lib="webworker" />
// 물리 워커 — Rust 코어(wasm) 하나를 맡아 자기 몫의 다발을 적분한다.
// 메인 스레드가 RF 시계·자기장 프로그램을 덩어리(chunk) 목록으로 보내면 차례로 돌리고
// 입자 위치·방출 광자·잃은 입자를 돌려준다.

interface CoreExports {
  memory: WebAssembly.Memory;
  reset(): void;
  seed(s: number): void;
  set_species(i: number, q: number, m: number, cg: number): void;
  set_lattice(ka: number, kq: number, kq2: number, kn: number, apArc: number, apStr: number, rho: number): void;
  set_machine(b0: number, v: number, h: number, betaS: number, srK: number, quantum: number, emitK: number, phiS: number): void;
  set_phase(ph: number, t: number): void;
  add_bunch(start: number, count: number, sp: number, s0: number, dir: number, sx: number, sxp: number, ss: number, sd: number, p0: number): void;
  step(n: number, dt: number): void;
  clear_emit(): void;
  n_emit(): number;
  lost(): number;
  count(): number;
  rf_gain(): number;
  sr_loss(): number;
  out_ptr(): number;
  emit_ptr(): number;
  track_ptr(): number;
  trace(px: number, py: number, pz: number, q: number, m: number, bsol: number, rsol: number, rstop: number, xstop: number, ironIn: number, ironOut: number, ds: number, x0: number, y0: number, z0: number): number;
}

let core: CoreExports | null = null;

export interface Chunk {
  n: number;
  dt: number;
  b0: number;
  v: number;
  h: number;
  betaS: number;
  srK: number;
  quantum: number;
  emitK: number;
  phiS: number;
  phase: number;
  t: number;
}

self.onmessage = async (ev: MessageEvent) => {
  const m = ev.data;
  if (m.type === "init") {
    const { instance } = await WebAssembly.instantiate(m.bytes as ArrayBuffer, {});
    core = instance.exports as unknown as CoreExports;
    core.seed(m.seed);
    (self as DedicatedWorkerGlobalScope).postMessage({ type: "ready", id: m.id });
    return;
  }
  if (!core) return;
  const c = core;
  if (m.type === "setup") {
    c.reset();
    c.set_lattice(m.lattice.ka, m.lattice.kq, m.lattice.kq2, m.lattice.kn, m.lattice.apArc, m.lattice.apStr, m.lattice.rho);
    m.species.forEach((s: { q: number; m: number; cg: number }, i: number) => c.set_species(i, s.q, s.m, s.cg));
    for (const b of m.bunches) c.add_bunch(b.start, b.count, b.sp, b.s0, b.dir, b.sx, b.sxp, b.ss, b.sd, b.p0);
    c.step(0, 0.25);
    const out = new Float32Array(c.memory.buffer, c.out_ptr(), c.count() * 4).slice();
    (self as DedicatedWorkerGlobalScope).postMessage({ type: "setup", out }, [out.buffer]);
    return;
  }
  if (m.type === "step") {
    c.clear_emit();
    let gain = 0,
      sr = 0;
    for (const k of m.chunks as Chunk[]) {
      c.set_machine(k.b0, k.v, k.h, k.betaS, k.srK, k.quantum, k.emitK, k.phiS);
      c.set_phase(k.phase, k.t);
      c.step(k.n, k.dt);
      gain += c.rf_gain();
      sr += c.sr_loss();
    }
    const n = c.count();
    const out = new Float32Array(c.memory.buffer, c.out_ptr(), n * 4).slice();
    const ne = c.n_emit();
    const emit = new Float32Array(c.memory.buffer, c.emit_ptr(), ne * 8).slice();
    (self as DedicatedWorkerGlobalScope).postMessage(
      { type: "step", out, emit, lost: c.lost(), gain, sr, seq: m.seq },
      [out.buffer, emit.buffer],
    );
    return;
  }
  if (m.type === "trace") {
    // 검출기 궤적: 여러 입자를 한 번에
    const res: Float32Array[] = [];
    for (const p of m.particles as number[][]) {
      const [px, py, pz, q, mass, rstop, xstop, x0 = 0, y0 = 0, z0 = 0] = p;
      const n = c.trace(px, py, pz, q, mass, m.bsol, m.rsol, rstop, xstop, m.ironIn, m.ironOut, m.ds, x0, y0, z0);
      res.push(new Float32Array(c.memory.buffer, c.track_ptr(), n * 4).slice());
    }
    (self as DedicatedWorkerGlobalScope).postMessage({ type: "trace", id: m.id, res }, res.map((r) => r.buffer));
  }
};
