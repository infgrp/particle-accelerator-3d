// 엔진: three.js 장면 + 물리 워커 + 충돌 연출을 한데 묶는다 (React UI 는 snapshot 만 읽는다)
import * as THREE from "three";
import { World } from "../scene/world";
import { MachineScene, at, type Label } from "../scene/machine";
import { BeamView } from "../scene/beam";
import { Sparks, type SparkSpawn } from "../scene/sparks";
import { DetectorView, IP, B_SOL, R_SOL, IRON_IN, IRON_OUT, buildEvent, trackCross, type EventView, type EvParticle } from "../scene/detector";
import { QuantumView } from "../scene/quantum";
import { VertexZoom } from "../scene/vertexZoom";
import { Accelerator, defaultParams, type Params } from "../sim/accelerator";
import { BEAM_Y, CIRC, MACHINES, S_IP, S_RF, project, type MachineId, L } from "../sim/geometry";

export interface RawEvent {
  proc: string;
  rs: number;
  p: number[][];
}

export interface EventRecord {
  n: number;
  proc: string;
  procLabel: string;
  boson: string;
  channel: string;
  invisible: boolean;
  masses: EventView["masses"];
  nTracks: number;
  nTowers: number;
  met: number;
  sumEt: number;
  rs: number;
  towers: { eta: number; phi: number; E: number; em: boolean }[];
  feyn: string;
  /** 최종 입자 (화면 좌표: x = 빔 축, y = 위, z = 가로) — 안개상자 사진용 */
  parts: { pdg: number; q: number; m: number; kind: string; p: [number, number, number]; E: number; v: [number, number, number] }[];
  /** τ 비행 거리 [m] */
  tauL: number[];
  machine: string;
}

export interface ShotDef {
  id: string;
  name: string;
  pos: () => THREE.Vector3;
  target: () => THREE.Vector3;
  fov?: number;
}

const PROC_LABEL: Record<string, string> = {
  Z_ll: "Z → ℓ⁺ℓ⁻",
  W_lnu: "W → ℓν",
  dijet: "쿼크·글루온 산란 → 제트 2개",
  ttbar: "꼭대기 쿼크 쌍 t t̄",
  H_yy: "힉스 → γγ",
  H_ZZ_4l: "힉스 → ZZ* → 4ℓ",
  Z_qq: "Z → q q̄ (하드론 제트)",
  Z_mumu: "Z → μ⁺μ⁻",
  Z_ee: "Z → e⁺e⁻",
  Z_tautau: "Z → τ⁺τ⁻",
  WW: "e⁺e⁻ → W⁺W⁻",
  Z_nunu: "Z → ν ν̄ (보이지 않음)",
};
/** 파인먼 그림 틀 이름 (UI 가 그린다) */
const PROC_FEYN: Record<string, string> = {
  Z_ll: "qq_s_Z_ll",
  W_lnu: "qq_s_W_lnu",
  dijet: "gg_t_gg",
  ttbar: "gg_s_tt",
  H_yy: "gg_H_yy",
  H_ZZ_4l: "gg_H_ZZ",
  Z_qq: "ee_s_Z_qq",
  Z_mumu: "ee_s_Z_mumu",
  Z_ee: "ee_s_Z_ee",
  Z_tautau: "ee_s_Z_tautau",
  WW: "ee_WW",
  Z_nunu: "ee_s_Z_nunu",
};
const Z_CH_PROC = ["Z_qq", "Z_nunu", "Z_ee", "Z_mumu", "Z_tautau"];

const MZ = 91.1876,
  GZ = 2.4952;

/** Z 공명 단면적 (상대값, √s 에서) — 상대론적 브라이트–비그너 */
export function zShape(rs: number, nNu = 3) {
  // 중성미자 세대가 하나 늘면 Γ_Z 가 Γ_νν = 0.1668 GeV 만큼 커지고 봉우리는 (Γ₃/Γ)² 로 낮아진다
  const s = rs * rs;
  const gam = GZ + (nNu - 3) * 0.1668;
  const f = (s * gam * gam) / ((s - MZ * MZ) ** 2 + (s * s * gam * gam) / (MZ * MZ));
  return f * (GZ / gam) ** 2;
}

/** 다발 타기 카메라: 다발 위치 sCam 에서 3.6 m 뒤.
 *  동굴 벽(IP 에서 15 m)을 지나면 빔 축으로 내려오고, 나갈 때 다시 자석 위로 올라간다 */
function ridePose(sCam: number, pos: THREE.Vector3, tgt: THREE.Vector3) {
  const sc = sCam - 3.6;
  const d = sc - S_IP;
  const t = Math.min(1, Math.max(0, (Math.abs(d - CIRC * Math.round(d / CIRC)) - 14.6) / (10.5 - 14.6)));
  const f = t * t * (3 - 2 * t);
  // RF 공동 앞뒤의 도파관(빔 위로 천장까지 선 강철 상자)을 뚫지 않게, RF 구간에서는 바깥쪽으로 비켜 지나간다
  let g = 0;
  for (const r of S_RF) {
    const e = Math.abs(sc - r);
    const k = Math.min(1, Math.max(0, (e - 7) / (3.5 - 7)));
    g = Math.max(g, k * k * (3 - 2 * k));
  }
  at(sc, (0.25 + 0.75 * g) * (1 - f), BEAM_Y + 1.15 * (1 - f), pos);
  at(sCam + 5, 0, BEAM_Y, tgt);
}

export class Engine {
  world: World;
  machine: MachineScene;
  beam!: BeamView;
  sparks: Sparks;
  detector: DetectorView;
  quantum: QuantumView;
  acc: Accelerator;
  events: Record<MachineId, RawEvent[]> = { tevatron: [], lep: [] };
  masses: { data: Float32Array; meta: Record<string, { offset: number; count: number }> } | null = null;
  liveMasses: { mll: number[]; myy: number[]; m4l: number[] } = { mll: [], myy: [], m4l: [] };
  eventLog: EventRecord[] = [];
  eventCount = 0;
  currentShot = "overview";
  /** 사용자가 고른 블룸 세기 (다발을 탈 때는 이보다 약하게 쓴다) */
  bloomBase = 0.7;
  private bloomK = 1;
  shots: ShotDef[];
  labelsEl: HTMLElement;
  /** τ 붕괴 꼭짓점 확대창 */
  vzoom: VertexZoom;
  private labelEls: { el: HTMLElement; l: Label }[] = [];
  private last = performance.now();
  private evBusy = false;
  private pendingCrossings = 0;
  private resumeAt = -1;
  private clock = 0;
  showLabels = true;
  ready = false;
  status = "준비 중…";
  onEvent: ((e: EventRecord) => void) | null = null;
  quality: number;
  simFixed = 0; // > 0 이면 고정 시간 간격 (헤드리스 캡처용)
  autoCinematic = true;
  srSparks = true;

  constructor(canvas: HTMLCanvasElement, labelsEl: HTMLElement, quality = 1) {
    this.quality = quality;
    this.world = new World(canvas, quality);
    this.labelsEl = labelsEl;
    this.vzoom = new VertexZoom(document.body);
    this.machine = new MachineScene(this.world);
    this.sparks = new Sparks(this.world.renderer, this.world.scene);
    this.sparks.setIP(IP);
    this.detector = new DetectorView(this.world, this.sparks);
    this.quantum = new QuantumView(this.world.scene, IP, 1.25);
    this.acc = new Accelerator(defaultParams("tevatron"));
    const dip = () => this.machine.dipoleRanges().find((d) => d.q === 1 && d.k === 2)!;
    this.shots = [
      { id: "overview", name: "전체 모습", pos: () => new THREE.Vector3(-40, 120, -205), target: () => new THREE.Vector3(0, 0, -12), fov: 50 },
      { id: "tunnel", name: "터널 안", pos: () => at(L + 14, 1.5, 1.85), target: () => at(L + 30, -0.4, BEAM_Y), fov: 62 },
      { id: "glass", name: "유리 빔관 · RF", pos: () => at(S_RF[0] - 8.5, 1.9, 2.0), target: () => at(S_RF[0] - 1.5, 0, BEAM_Y), fov: 55 },
      {
        id: "dipole",
        name: "절개 쌍극 자석",
        pos: () => at((dip().a + dip().b) / 2 - 3.2, 1.8, 2.1),
        target: () => at((dip().a + dip().b) / 2 + 0.5, 0, BEAM_Y),
        fov: 55,
      },
      { id: "rf", name: "초전도 가속 공동", pos: () => at(S_RF[1] - 5, 1.9, 2.1), target: () => at(S_RF[1], 0, BEAM_Y), fov: 55 },
      { id: "detector", name: "검출기", pos: () => IP.clone().add(new THREE.Vector3(11, 6, -13)), target: () => IP.clone().add(new THREE.Vector3(0, 0.6, 0)), fov: 55 },
      { id: "ip", name: "충돌점 가까이", pos: () => IP.clone().add(new THREE.Vector3(1.9, 1.3, -2.9)), target: () => IP.clone(), fov: 55 },
      { id: "ride", name: "다발 타고 달리기", pos: () => at(S_IP - 4, 0.3, BEAM_Y + 0.4), target: () => at(S_IP + 6, 0, BEAM_Y), fov: 70 },
    ];
  }

  async init(onStatus: (s: string) => void) {
    const base = document.baseURI;
    const url = (p: string) => new URL(p, base).href;
    onStatus("장치 조립 중…");
    this.machine.build();
    this.detector.build();
    this.buildOverviewAids();
    onStatus("HDRI 환경 불러오는 중…");
    const envP = this.world.loadEnv(url("tex/tunnel.hdr")).catch((e) => console.warn(e));
    onStatus("물리 엔진(Rust → WebAssembly) 시작…");
    const nW = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 1));
    await this.acc.init(nW);
    await this.acc.inject();
    this.beam = new BeamView(this.world.scene, this.acc, this.machine);
    this.beam.rebuild();
    onStatus("사건 자료·파동함수 불러오는 중…");
    const [pp, ee, mb, mj] = await Promise.all([
      fetch(url("data/events_pp.json")).then((r) => r.json()),
      fetch(url("data/events_ee.json")).then((r) => r.json()),
      fetch(url("data/masses.bin")).then((r) => r.arrayBuffer()),
      fetch(url("data/masses.json")).then((r) => r.json()),
      this.quantum.load(new URL("./", base).href),
    ]);
    this.events.tevatron = pp.events;
    this.events.lep = ee.events;
    this.masses = { data: new Float32Array(mb), meta: mj };
    await envP;
    this.acc.onCrossing = () => this.crossing();
    this.machine.labels.concat(this.detector.labels).forEach((l) => {
      const el = document.createElement("div");
      el.className = "lbl";
      el.innerHTML = `<b>${l.text}</b>${l.sub ? `<span>${l.sub}</span>` : ""}`;
      this.labelsEl.appendChild(el);
      this.labelEls.push({ el, l });
    });
    this.goShot("overview", 0.01);
    this.ready = true;
    onStatus("");
  }

  aerial = new THREE.Group();
  orbitLine!: THREE.Line;

  /** 위에서 내려다볼 때만: 땅 · 격자 · 설계 궤도 선 · 비스듬한 햇빛 */
  private buildOverviewAids() {
    const sc = this.world.scene;
    const ground = new THREE.Mesh(new THREE.CircleGeometry(420, 96), new THREE.MeshStandardMaterial({ color: 0x111820, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.06;
    sc.add(ground);
    const grid = new THREE.GridHelper(640, 64, 0x24425f, 0x152435);
    grid.position.y = -0.03;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.55;
    this.aerial.add(grid);
    const sun = new THREE.DirectionalLight(0xdfe8ff, 2.2);
    sun.position.set(-120, 200, -160);
    this.aerial.add(sun, sun.target);
    sc.add(this.aerial);
    const pts: THREE.Vector3[] = [];
    for (let s = 0; s <= CIRC; s += 1) pts.push(at(s, 0, BEAM_Y + 0.02));
    this.orbitLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x58c8ff, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    sc.add(this.orbitLine);
  }

  // ── 운전 ──
  async setMachine(id: MachineId) {
    this.quantum.stop();
    this.detector.clear();
    this.evBusy = false;
    this.wantEvent = false;
    this.acc.paused = false;
    Object.assign(this.acc.params, defaultParams(id), {
      turbo: this.acc.params.turbo,
      perBunch: this.acc.params.perBunch,
      quantum: this.acc.params.quantum,
      turnsPerSec: this.acc.params.turnsPerSec,
    });
    this.liveMasses = { mll: [], myy: [], m4l: [] };
    await this.waitIdle();
    await this.acc.inject();
    this.beam.rebuild();
  }

  async reinject() {
    await this.waitIdle();
    await this.acc.inject();
    this.beam.rebuild();
  }

  async jump() {
    await this.waitIdle();
    await this.acc.jumpToTarget();
    this.beam.rebuild();
  }

  private waitIdle() {
    return new Promise<void>((res) => {
      const chk = () => (this.acc.busy ? setTimeout(chk, 10) : res());
      chk();
    });
  }

  setParams(p: Partial<Params>) {
    Object.assign(this.acc.params, p);
  }

  // ── 카메라 ──
  goShot(id: string, dur = 2.4) {
    const s = this.shots.find((x) => x.id === id);
    if (!s) return;
    this.currentShot = id;
    if (id === "ride") {
      this.startRide(dur);
      return;
    }
    this.world.flyTo(s.pos(), s.target(), dur, s.fov);
  }

  /**
   * 다발 타고 달리기: 카메라를 설계 궤도 위 거리 s 로만 움직여 다발 바로 뒤에 붙인다.
   * (예전처럼 세계 좌표로 늦게 따라가면 40 m 이상 뒤처져 곡선에서 고리 안쪽 벽을 뚫고 지나갔다)
   * 다발 속도를 추정해 앞서 나가게 하고, 시작할 때는 지금 시점에서 부드럽게 붙는다.
   * 카메라는 장치 위(빔에서 약 1.2 m)에 둔다 — 쌍극 자석 저온 용기(반지름 0.58 m)·RF 저온 용기(0.95 m) 밖.
   * 검출기 동굴에 들어서면 빔 축 위로 내려가 다발 바로 뒤에서 정면을 본다.
   * 이때 동굴 안 빔관·깔때기와 붉은 끝뚜껑은 숨기고, 절개로 떼어 낸 쪽은 붙여 닫힌 원통 굴을 지난다.
   */
  /** 확인용: 다발 타기 카메라를 궤도 거리 s 에 고정한다 (콘솔·헤드리스 점검) */
  rideAt(s: number) {
    this.currentShot = "ride";
    this.world.cancelFlight();
    this.world.follow = (camera, ctl) => {
      ridePose(s, camera.position, ctl.target);
      camera.fov = 70;
      camera.updateProjectionMatrix();
    };
  }

  private startRide(dur: number) {
    const w = this.world;
    w.cancelFlight();
    const cam = w.camera;
    const p0 = cam.position.clone(),
      t0 = w.controls.target.clone(),
      fov0 = cam.fov;
    const blendDur = Math.max(0.01, Math.min(dur, 1.8));
    const wrap = (d: number) => d - CIRC * Math.round(d / CIRC);
    let sCam = NaN,
      lastRaw = 0,
      vS = 0,
      tb = 0;
    const pos = new THREE.Vector3(),
      tgt = new THREE.Vector3();
    w.follow = (camera, ctl, dt) => {
      const c = this.acc.bunchCentroid(0);
      if (!c.n || dt <= 0) return;
      const raw = project(c.x, c.z).s;
      if (isNaN(sCam)) {
        sCam = raw;
        lastRaw = raw;
      }
      const dRaw = wrap(raw - lastRaw);
      lastRaw = raw;
      // 다발은 일꾼 계산이 끝날 때마다 몇 칸씩 건너뛰므로 속도를 매끈하게 추정한다
      if (Math.abs(dRaw) < CIRC / 4) vS += (dRaw / dt - vS) * (1 - Math.exp(-dt * 2.5));
      if (this.acc.paused) vS = 0;
      sCam += vS * dt + wrap(raw - sCam) * (1 - Math.exp(-dt * 3));
      sCam = ((sCam % CIRC) + CIRC) % CIRC;
      ridePose(sCam, pos, tgt);
      tb = Math.min(1, tb + dt / blendDur);
      if (tb < 1) {
        const e = tb < 0.5 ? 4 * tb * tb * tb : 1 - Math.pow(-2 * tb + 2, 3) / 2;
        camera.position.lerpVectors(p0, pos, e);
        ctl.target.lerpVectors(t0, tgt, e);
        camera.fov = fov0 + (70 - fov0) * e;
        camera.updateProjectionMatrix();
      } else {
        camera.position.copy(pos);
        ctl.target.copy(tgt);
        if (camera.fov !== 70) {
          camera.fov = 70;
          camera.updateProjectionMatrix();
        }
      }
    };
  }

  // ── 충돌 ──
  private crossing() {
    const P = this.acc.params;
    if (!P.collide || this.acc.stats.ramping || this.evBusy) return;
    this.pendingCrossings++;
    if (this.pendingCrossings < P.eventEvery) return;
    this.pendingCrossings = 0;
    // 전자–양전자: √s 가 Z 질량에서 멀면 사건이 드물다 (공명)
    if (P.machine === "lep") {
      const rs = 2 * this.acc.E;
      const rate = rs > 155 ? 0.6 : Math.min(1, zShape(rs) * 1.0 + 0.004);
      if (Math.random() > rate) return;
    }
    void this.startEvent();
  }

  /** 버튼 요청: 앞 충돌 연출이 끝나지 않았으면 기다렸다가 바로 다음에 일으킨다 */
  private wantEvent = false;
  triggerEvent() {
    if (this.evBusy || !this.ready) {
      this.wantEvent = true;
      return;
    }
    void this.startEvent();
  }

  /** 단추에 보여 줄 상태 */
  get eventState(): "idle" | "busy" | "queued" {
    return this.wantEvent ? "queued" : this.evBusy ? "busy" : "idle";
  }

  /** 카메라가 충돌점을 볼 수 있을 만큼 가까운가 */
  get nearIP() {
    return this.world.camera.position.distanceTo(IP) < 40;
  }

  private pickEvent(): { raw: RawEvent; boson: string; ch: number; invisible: boolean; procKey: string } | null {
    const id = this.acc.params.machine;
    const list = this.events[id];
    if (!list.length) return null;
    if (id === "lep") {
      const rs = 2 * this.acc.E;
      if (rs > 155) {
        const ww = list.filter((e) => e.proc === "WW");
        if (ww.length) return { raw: ww[Math.floor(Math.random() * ww.length)], boson: "W", ch: -1, invisible: false, procKey: "WW" };
      }
      const j = this.quantum.pickJump("Z");
      const ch = j ? j.ch : 0;
      const procKey = Z_CH_PROC[ch] ?? "Z_qq";
      if (procKey === "Z_nunu") return { raw: { proc: "Z_nunu", rs, p: [] }, boson: "Z", ch, invisible: true, procKey };
      const cand = list.filter((e) => e.proc === procKey);
      const raw = (cand.length ? cand : list)[Math.floor(Math.random() * (cand.length || list.length))];
      return { raw, boson: "Z", ch, invisible: false, procKey };
    }
    // 양성자: 과정 비율은 보기 좋게 고르게 (실제 단면적 비는 UI 에 따로 적는다)
    const procs = [...new Set(list.map((e) => e.proc))];
    const proc = procs[Math.floor(Math.random() * procs.length)];
    const cand = list.filter((e) => e.proc === proc);
    const raw = cand[Math.floor(Math.random() * cand.length)];
    let boson = "",
      ch = -1;
    if (proc.startsWith("H_")) {
      boson = "H";
      ch = proc === "H_yy" ? 6 : 5;
    } else if (proc === "Z_ll") {
      boson = "Z";
      ch = raw.p.some((q) => Math.abs(q[0]) === 13 && q[6] === 1) ? 3 : 2;
    } else if (proc === "W_lnu") boson = "W";
    else if (proc === "ttbar") boson = "t";
    return { raw, boson, ch, invisible: false, procKey: proc };
  }

  private async startEvent() {
    const pick = this.pickEvent();
    if (!pick) return;
    this.evBusy = true;
    this.detector.clear();
    this.vzoom.setEvent(null);
    // 다발을 타고 가는 중에는 빔을 멈추지 않는다 (지나가며 충돌만 본다)
    const near = this.world.camera.position.distanceTo(IP) < 40 && this.currentShot !== "ride";
    if (near && this.autoCinematic) this.acc.paused = true;
    // 사건 궤적은 미리 계산 (방위각은 나중에 빔 축 둘레로 돌린다 — 솔레노이드는 축대칭)
    const base = buildEvent(pick.raw, 0);
    const vis: EvParticle[] = [];
    for (const p of base.particles) {
      const pm = p.p.length();
      if (p.kind === "nu" || pm < 0.25) continue;
      if (Math.abs(p.p.x) / pm > 0.993) continue; // 빔관으로 빠져나감
      vis.push(p);
    }
    vis.sort((a, b) => b.E - a.E);
    const charged = vis.filter((p) => p.q !== 0 || p.kind === "gamma").slice(0, 140);
    const stopR = (k: EvParticle["kind"]) => (k === "mu" ? 7.3 : k === "e" || k === "gamma" ? 1.5 : 1.95);
    const stopX = (k: EvParticle["kind"]) => (k === "mu" ? 7.6 : k === "e" || k === "gamma" ? 3.0 : 3.2);
    const trP = this.acc.trace(
      charged.map((p) => [p.p.x, p.p.y, p.p.z, p.q, p.m, stopR(p.kind), stopX(p.kind), p.v.x, p.v.y, p.v.z]),
      { bsol: B_SOL, rsol: R_SOL, ironIn: IRON_IN, ironOut: IRON_OUT, ds: 0.01 },
    );
    const label = pick.boson === "Z" ? "Z" : pick.boson === "H" ? "H" : pick.boson;
    this.quantum.start(label, pick.ch);
    if (!near || !this.autoCinematic) {
      // 멀리 있으면 파동 단계를 짧게
      this.quantum.waveDur = 1.2;
      this.quantum.collapseDur = 0.4;
      this.quantum.bosonDur = 0.5;
    } else {
      this.quantum.waveDur = 3.4;
      this.quantum.collapseDur = 0.9;
      this.quantum.bosonDur = pick.boson ? 1.3 : 0.6;
    }
    let phi = 0;
    this.quantum.onCollapse = (a) => {
      phi = a;
    };
    this.quantum.onDecay = async () => {
      const tracks = await trP;
      const c = Math.cos(phi),
        s = Math.sin(phi);
      // 빔 축(x) 둘레 회전: (y, z) → 회전
      const rot = (v: THREE.Vector3) => new THREE.Vector3(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
      // 계산된 비적이 있으면 열량계 탑은 그 비적이 열량계 앞면에 실제로 닿은 곳에 (물질 속 에너지 손실로 더 휜 것까지 반영)
      // 앞면에 못 닿고 맴돈 입자는 탑을 남기지 않는다
      const traced = new Map<number, Float32Array>();
      charged.forEach((p, i) => p.q !== 0 && traced.set(base.particles.indexOf(p), tracks[i]));
      const towers0 = base.towers.flatMap((t) => {
        const pts = t.src !== undefined ? traced.get(t.src) : undefined;
        if (!pts) return [t];
        const hit = t.em ? trackCross(pts, 1.3) : (trackCross(pts, 1.8) ?? trackCross(pts, 1.3));
        return hit ? [{ ...t, dir: hit }] : [];
      });
      const ev: EventView = {
        ...base,
        particles: base.particles.map((p) => ({ ...p, p: rot(p.p), v: rot(p.v) })),
        towers: towers0
          .filter((t) => Math.abs(t.dir.x) / t.dir.length() < 0.993 && t.E > 0.4)
          .map((t) => ({ ...t, dir: rot(t.dir) })),
        met: rot(base.met),
        tracks: charged.map((p, i) => {
          const pts = tracks[i];
          for (let k = 0; k < pts.length; k += 4) {
            const y = pts[k + 1],
              z = pts[k + 2];
            pts[k + 1] = c * y - s * z;
            pts[k + 2] = s * y + c * z;
          }
          const pm = p.p.length();
          return { pts, kind: p.kind, q: p.q, pt: Math.hypot(p.p.y, p.p.z), p: pm, beta: pm / Math.sqrt(pm * pm + p.m * p.m) };
        }),
      };
      if (!pick.invisible) {
        this.detector.show(ev);
        this.vzoom.setEvent(ev);
      }
      this.record(pick, ev);
      this.resumeAt = this.clock + (near && this.autoCinematic ? 4.5 : 0.5);
    };
  }

  private record(pick: { raw: RawEvent; boson: string; ch: number; invisible: boolean; procKey: string }, ev: EventView) {
    this.eventCount++;
    // 그 과정에 맞는 불변 질량만 (t t̄ 사건의 우연한 광자 쌍 같은 것은 빼고)
    const k = pick.procKey;
    const m: EventView["masses"] = {};
    if (ev.masses.mll && (k === "Z_ll" || k === "Z_ee" || k === "Z_mumu")) m.mll = ev.masses.mll;
    if (ev.masses.myy && k === "H_yy") m.myy = ev.masses.myy;
    if (ev.masses.m4l && k === "H_ZZ_4l") m.m4l = ev.masses.m4l;
    if (m.mll && (pick.procKey === "Z_ll" || pick.procKey.startsWith("Z_"))) this.liveMasses.mll.push(m.mll);
    if (m.myy && pick.procKey === "H_yy") this.liveMasses.myy.push(m.myy);
    if (m.m4l && pick.procKey === "H_ZZ_4l") this.liveMasses.m4l.push(m.m4l);
    let sumEt = 0;
    const towers = ev.towers.map((t) => {
      const d = t.dir.clone().normalize();
      const th = Math.acos(THREE.MathUtils.clamp(d.x, -1, 1));
      const eta = -Math.log(Math.tan(th / 2));
      const ph = Math.atan2(d.z, d.y);
      sumEt += t.E * Math.sin(th);
      return { eta, phi: ph, E: t.E * Math.sin(th), em: t.em };
    });
    const ch = pick.boson === "Z" && pick.ch >= 0 ? this.quantum.decay.Z?.channels[pick.ch] : pick.boson === "H" && pick.ch >= 0 ? this.quantum.decay.H?.channels[pick.ch] : "";
    const rec: EventRecord = {
      n: this.eventCount,
      proc: pick.procKey,
      procLabel: PROC_LABEL[pick.procKey] ?? pick.procKey,
      boson: pick.boson,
      channel: ch ?? "",
      invisible: pick.invisible,
      masses: m,
      nTracks: ev.tracks.filter((t) => t.q !== 0).length,
      nTowers: ev.towers.length,
      met: Math.hypot(ev.met.y, ev.met.z),
      sumEt,
      rs: pick.raw.rs,
      towers,
      feyn: PROC_FEYN[pick.procKey] ?? "",
      parts: ev.particles.map((q) => ({ pdg: q.pdg, q: q.q, m: q.m, kind: q.kind, p: [q.p.x, q.p.y, q.p.z] as [number, number, number], E: q.E, v: [q.v.x, q.v.y, q.v.z] as [number, number, number] })),
      tauL: ev.tauL,
      machine: this.acc.params.machine,
    };
    this.eventLog.unshift(rec);
    if (this.eventLog.length > 30) this.eventLog.pop();
    this.onEvent?.(rec);
  }

  // ── 매 프레임 ──
  frame() {
    const now = performance.now();
    let dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    if (this.simFixed > 0) dt = this.simFixed;
    this.clock += dt;
    if (!this.ready) {
      this.world.update(dt);
      this.world.render();
      return;
    }
    const W = this.world;
    if (this.resumeAt > 0 && this.clock >= this.resumeAt) {
      this.acc.paused = false;
      this.resumeAt = -1;
      setTimeout(() => (this.evBusy = false), 2500);
    }
    if (this.wantEvent && !this.evBusy) {
      this.wantEvent = false;
      void this.startEvent();
    }
    this.acc.frame(dt);
    this.spawnEmits();
    const h = W.renderer.domElement.height;
    const cam = W.camera;
    W.update(dt);
    // 위에서 내려다보면 터널 지붕을 잘라 낸다
    const high = cam.position.y > 20;
    this.machine.roof.value = high ? 2.3 : 99;
    this.machine.cavernTop.visible = !high;
    this.aerial.visible = high;
    // 검출기 동굴 안은 자체 투광등이 있으므로 카메라 조명을 끈다 (가까운 면이 하얗게 타는 것 방지)
    if (Math.abs(cam.position.x) < 15 && Math.abs(cam.position.z - IP.z) < 11) W.camLight.intensity = 0;
    this.orbitLine.visible = high;
    this.beam.update(cam, h, true);
    if (cam.position.distanceTo(IP) < 14) {
      // 충돌점 가까이: 다발 빛무리·점광원이 화면을 하얗게 덮지 않게
      this.beam.glows.forEach((g) => (g.visible = false));
      this.beam.lights.forEach((l) => (l.intensity = 0));
    }
    this.machine.update(this.clock, this.acc.phase);
    this.sparks.update(dt, cam, h);
    this.detector.update(dt);
    this.quantum.update(dt);
    const riding = this.currentShot === "ride";
    if (riding) {
      // 타고 가는 중: 충돌점의 파동 구름 속으로 들어가면 화면이 하얗게 덮이므로 숨긴다
      this.quantum.group.visible = false;
    }
    // 절개로 떼어 낸 쪽을 붙여, 검출기 안을 닫힌 원통 굴처럼 지나가게 한다
    this.detector.cutFill.visible = riding;
    this.detector.endcaps.visible = !riding;
    this.detector.setRide(riding);
    // 타고 가는 중에는 바로 앞 저온 용기 위에 비친 형광등이 블룸으로 부풀어 화면 가운데를 하얗게 가리므로 번짐을 줄인다
    this.bloomK += ((riding ? 0.3 : 1) - this.bloomK) * (1 - Math.exp(-dt * 3));
    W.bloom.strength = this.bloomBase * this.bloomK;
    for (const m of this.machine.cavernPipes) m.visible = !riding;
    // 충돌점 가까이에서 τ 사건을 보면 붕괴 꼭짓점 확대창 (타고 가는 중에는 숨김)
    const ipD = cam.position.distanceTo(IP);
    this.vzoom.update(cam, !riding && ipD < 20 && !!this.detector.current, this.detector.evTime, ipD);
    this.updateLabels();
    W.render();
  }

  private spawnEmits() {
    const em = this.acc.emits;
    if (!em.length) return;
    const list: SparkSpawn[] = [];
    for (const e of em) {
      for (let k = 0; k < e.length; k += 8) {
        const o = new THREE.Vector3(e[k], e[k + 1] + BEAM_Y, e[k + 2]);
        const d = new THREE.Vector3(e[k + 3], e[k + 4], e[k + 5]);
        if (e[k + 7] === 1) {
          // 벽에 부딪힌 입자: 불꽃 소나기
          for (let i = 0; i < 24; i++) {
            const v = d.clone().multiplyScalar(1.5 + Math.random() * 2).add(new THREE.Vector3((Math.random() - 0.5) * 3, Math.random() * 2.5, (Math.random() - 0.5) * 3));
            list.push({ o: o.clone(), v, type: 3, life: 0.8 + Math.random() * 0.9 });
          }
        } else if (this.srSparks) {
          // 싱크로트론 복사 광자: 접선 방향으로 곧게
          list.push({ o, v: d.multiplyScalar(26), type: 2, life: 0.25 });
        }
      }
    }
    this.acc.emits = [];
    this.sparks.spawn(list);
  }

  private updateLabels() {
    const cam = this.world.camera;
    const w = window.innerWidth,
      h = window.innerHeight;
    const v = new THREE.Vector3();
    for (const { el, l } of this.labelEls) {
      const d = cam.position.distanceTo(l.pos);
      // 타고 가는 중에는 검출기 이름표가 화면 가운데를 가리므로 숨긴다
      const hide = this.currentShot === "ride" && this.detector.labels.includes(l);
      if (!this.showLabels || hide || d > l.range || d < 0.8) {
        el.style.display = "none";
        continue;
      }
      v.copy(l.pos).project(cam);
      if (v.z > 1 || v.x < -1.1 || v.x > 1.1 || v.y < -1.1 || v.y > 1.1) {
        el.style.display = "none";
        continue;
      }
      el.style.display = "block";
      el.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) translate(-50%, -100%)`;
      el.style.opacity = String(Math.min(1, (l.range - d) / (l.range * 0.25)));
    }
  }

  massSample(key: "mll" | "myy" | "m4l") {
    if (!this.masses) return new Float32Array(0);
    const m = this.masses.meta[key];
    return this.masses.data.subarray(m.offset, m.offset + m.count);
  }

  get machineInfo() {
    return MACHINES[this.acc.params.machine];
  }

  get circ() {
    return CIRC;
  }
}
