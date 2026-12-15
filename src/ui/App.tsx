import { useEffect, useRef, useState } from "react";
import { Pane } from "tweakpane";
import { Engine, type EventRecord } from "../app/engine";
import type { Stats } from "../sim/accelerator";
import { MACHINES, type MachineId } from "../sim/geometry";
import { rampChart, massChart, zChart, etaPhiChart, feynChart, decayChart } from "./charts";
import type { EndView } from "../babylon/endView";
import { CloudChamber, COLORS as CH_COLORS, type ChamberView } from "./chamber";

const qs = new URLSearchParams(location.search);

type Tab = "ramp" | "mass" | "z" | "etaphi" | "feyn" | "decay" | "end";
const TABS: [Tab, string][] = [
  ["ramp", "가속 기록"],
  ["mass", "불변 질량"],
  ["z", "Z 공명"],
  ["etaphi", "η–φ 지도"],
  ["feyn", "파인먼 그림"],
  ["decay", "붕괴 (QuTiP)"],
  ["end", "빔 단면 (Babylon)"],
];

function fmt(v: number, d = 3) {
  if (!isFinite(v)) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  return v.toPrecision(d);
}

function fmtTime(sec: number) {
  if (!isFinite(sec)) return "–";
  if (sec < 1e-6) return `${(sec * 1e9).toFixed(1)} ns`;
  if (sec < 1e-3) return `${(sec * 1e6).toFixed(1)} μs`;
  if (sec < 1) return `${(sec * 1e3).toFixed(1)} ms`;
  if (sec < 120) return `${sec.toFixed(1)} 초`;
  return `${(sec / 60).toFixed(1)} 분`;
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelsRef = useRef<HTMLDivElement>(null);
  const paneRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<HTMLDivElement>(null);
  const endRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<Engine | null>(null);
  const endViewRef = useRef<EndView | null>(null);
  const [status, setStatus] = useState("불러오는 중…");
  const [stats, setStats] = useState<Stats | null>(null);
  const [machine, setMachine] = useState<MachineId>("tevatron");
  const [shot, setShot] = useState("overview");
  const [tab, setTab] = useState<Tab>("ramp");
  const [massKey, setMassKey] = useState<"mll" | "myy" | "m4l">("mll");
  const [lastEv, setLastEv] = useState<EventRecord | null>(null);
  const [toast, setToast] = useState<EventRecord | null>(null);
  const [panelOpen, setPanelOpen] = useState(!qs.has("clean"));
  const [chartOpen, setChartOpen] = useState(!qs.has("clean"));
  const [endApi, setEndApi] = useState("");
  const chamberCv = useRef<HTMLCanvasElement>(null);
  const chamberRef = useRef<CloudChamber | null>(null);
  const [chamberOn, setChamberOn] = useState(!qs.has("clean") || qs.has("chamber"));
  const chamberOnRef = useRef(chamberOn);
  chamberOnRef.current = chamberOn;
  const [chamberEv, setChamberEv] = useState<EventRecord | null>(null);
  const [chView, setChView] = useState<ChamberView>(qs.get("chview") === "end" ? "end" : "side");
  const [chLabels, setChLabels] = useState(true);
  const [chBig, setChBig] = useState(qs.has("chbig"));
  const [chHold, setChHold] = useState(false);
  const chHoldRef = useRef(false);
  chHoldRef.current = chHold;
  const [, force] = useState(0);

  // 엔진 시작
  useEffect(() => {
    const quality = Number(qs.get("q") ?? (window.devicePixelRatio > 1.5 ? 1 : 1.5));
    const eng = new Engine(canvasRef.current!, labelsRef.current!, quality);
    engineRef.current = eng;
    (window as unknown as { __eng: Engine }).__eng = eng;
    if (qs.has("sim")) eng.simFixed = Number(qs.get("sim")) || 1 / 30;
    let raf = 0;
    let last = performance.now();
    const loop = () => {
      const now = performance.now();
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      eng.frame();
      if (chamberOnRef.current) chamberRef.current?.frame(dt);
      endViewRef.current?.update(eng.acc, 0, 1 / 60);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    eng.onEvent = (e) => {
      setLastEv(e);
      if (chamberOnRef.current) {
        if (!chHoldRef.current) setChamberEv(e);
      } else setToast(e);
    };
    eng
      .init(setStatus)
      .then(async () => {
        const m = qs.get("machine") as MachineId | null;
        if (m && MACHINES[m]) {
          setMachine(m);
          await eng.setMachine(m);
        }
        if (qs.has("turbo")) eng.setParams({ turbo: true });
        if (qs.get("collide") === "0") eng.setParams({ collide: false });
        if (qs.has("jump")) await eng.jump();
        const s = qs.get("shot");
        if (s) {
          setShot(s);
          eng.goShot(s, 0.01);
        }
        if (qs.has("event")) setTimeout(() => eng.triggerEvent(), Number(qs.get("event")) || 300);
        setStatus("");
        (window as unknown as { __ready: boolean }).__ready = true;
      })
      .catch((e) => {
        console.error(e);
        setStatus("시작하지 못했다: " + (e?.message ?? e));
      });
    const iv = setInterval(() => {
      setStats({ ...eng.acc.stats, history: eng.acc.stats.history });
    }, 250);
    return () => {
      cancelAnimationFrame(raf);
      clearInterval(iv);
    };
  }, []);

  // Tweakpane 조절판
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng || !paneRef.current || status) return;
    const pane = new Pane({ container: paneRef.current, title: "조절판" });
    const P = eng.acc.params;
    const m = MACHINES[P.machine];
    const f1 = pane.addFolder({ title: "가속" });
    f1.addBinding(P, "eTarget", { label: "목표 에너지 [GeV]", min: m.eInj, max: m.eMax, step: m.id === "lep" ? 0.1 : 5 });
    f1.addBinding(P, "autoRamp", { label: "자동 가속" });
    f1.addBinding(P, "rampRate", { label: "바퀴당 증가율", min: 0.0002, max: 0.004, step: 0.0001, format: (v: number) => `${(v * 100).toFixed(2)} %` });
    f1.addBinding(P, "rfOn", { label: "RF 켜기" });
    f1.addBinding(P, "vScale", { label: "RF 전압 배율", min: 0.3, max: 3, step: 0.05 });
    f1.addBinding(P, "bError", { label: "자기장 어긋남", min: -0.004, max: 0.004, step: 0.0001, format: (v: number) => `${(v * 100).toFixed(2)} %` });
    f1.addButton({ title: "목표 에너지로 바로 (램프 건너뛰기)" }).on("click", () => void eng.jump());
    f1.addButton({ title: "다시 주입" }).on("click", () => void eng.reinject());
    const f2 = pane.addFolder({ title: "속도 · 입자" });
    f2.addBinding(P, "turnsPerSec", { label: "초당 바퀴", min: 0.05, max: 3, step: 0.05 });
    f2.addBinding(P, "turbo", { label: "터보 (빠른 가속)" });
    f2.addBinding(P, "quantum", { label: "양자 요동 배율", min: 0, max: 1, step: 0.01 });
    const pb = { perBunch: P.perBunch };
    f2.addBinding(pb, "perBunch", { label: "다발당 입자", options: { "250": 250, "500": 500, "1000": 1000, "2000": 2000 } }).on("change", async (e) => {
      eng.setParams({ perBunch: e.value });
      await eng.reinject();
    });
    const f3 = pane.addFolder({ title: "충돌" });
    f3.addBinding(P, "collide", { label: "충돌 켜기" });
    f3.addBinding(P, "eventEvery", { label: "교차 몇 번마다", min: 1, max: 12, step: 1 });
    f3.addBinding(eng, "autoCinematic", { label: "가까우면 멈춰 보기" });
    f3.addButton({ title: "지금 충돌 하나" }).on("click", () => eng.triggerEvent());
    const f4 = pane.addFolder({ title: "보기", expanded: false });
    const look = { glow: 1, bloom: eng.bloomBase, exposure: 1 };
    f4.addBinding(look, "glow", { label: "유리 빛 번짐", min: 0, max: 3, step: 0.05 }).on("change", (e) => (eng.machine.glassUniforms.uGlow.value = e.value));
    f4.addBinding(look, "bloom", { label: "블룸", min: 0, max: 2, step: 0.05 }).on("change", (e) => (eng.bloomBase = e.value));
    f4.addBinding(look, "exposure", { label: "노출", min: 0.3, max: 2.5, step: 0.05 }).on("change", (e) => (eng.world.renderer.toneMappingExposure = e.value));
    f4.addBinding(eng, "showLabels", { label: "이름표" });
    f4.addBinding(eng, "srSparks", { label: "복사 광자 불꽃" });
    return () => pane.dispose();
  }, [status, machine]);

  // 그래프 다시 그리기
  useEffect(() => {
    const eng = engineRef.current;
    const el = chartRef.current;
    if (!eng || !el || !stats || !chartOpen) return;
    if (tab === "ramp") rampChart(el, stats, MACHINES[machine].eTop);
    else if (tab === "mass") massChart(el, massKey, eng.massSample(massKey), eng.liveMasses[massKey]);
    else if (tab === "z") zChart(el, 2 * stats.E);
    else if (tab === "etaphi") etaPhiChart(el, lastEv);
    else if (tab === "feyn") feynChart(el, lastEv?.feyn ?? "");
    else if (tab === "decay") {
      const b = lastEv?.boson === "H" ? "H" : "Z";
      const ch = lastEv && lastEv.boson === b ? (eng.quantum.decay[b]?.channels.indexOf(lastEv.channel) ?? -1) : -1;
      decayChart(el, eng.quantum.decay[b], ch);
    }
  }, [tab === "ramp" || tab === "z" ? stats : stats !== null, tab, massKey, lastEv, chartOpen, machine]);

  // Babylon 창 (필요할 때만 불러온다)
  useEffect(() => {
    if (tab !== "end" || endViewRef.current || !endRef.current) return;
    let alive = true;
    import("../babylon/endView").then(async ({ EndView }) => {
      if (!alive) return;
      const v = new EndView();
      await v.init(endRef.current!);
      endViewRef.current = v;
      setEndApi(v.api);
    });
    return () => {
      alive = false;
    };
  }, [tab]);

  // 안개상자 사진: 캔버스가 생기면 만들고, 사건·보기가 바뀌면 다시 찍는다
  useEffect(() => {
    if (!chamberEv || !chamberCv.current) return;
    let ch = chamberRef.current;
    if (!ch || (ch as unknown as { canvas: HTMLCanvasElement }).canvas !== chamberCv.current) {
      ch = new CloudChamber(chamberCv.current);
      chamberRef.current = ch;
      (window as unknown as { __chamber: CloudChamber }).__chamber = ch;
    }
    ch.view = chView;
    ch.showLabels = chLabels;
    ch.show(chamberEv);
  }, [chamberEv, chView]);
  useEffect(() => {
    if (chamberRef.current) chamberRef.current.showLabels = chLabels;
  }, [chLabels]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 7000);
    return () => clearTimeout(t);
  }, [toast]);

  const eng = engineRef.current;
  const M = MACHINES[machine];
  const st = stats;
  const changeMachine = async (id: MachineId) => {
    if (!eng || id === machine) return;
    setMachine(id);
    setLastEv(null);
    await eng.setMachine(id);
    force((x) => x + 1);
  };
  const go = (id: string) => {
    setShot(id);
    eng?.goShot(id);
  };
  // ⚡ 충돌: 멀리 있으면 먼저 충돌점 가까이로 날아간 뒤 일으킨다
  const fire = () => {
    if (!eng) return;
    if (!eng.nearIP) {
      go("ip");
      setTimeout(() => eng.triggerEvent(), 2300);
    } else eng.triggerEvent();
    force((x) => x + 1);
  };
  const evState = eng?.eventState ?? "idle";

  // "실제라면" 환산
  const realTurn = st ? 1 / Math.max(st.fRevReal, 1e-9) : 0;
  const realRampTurns = st && st.K > 0 ? st.turns * st.K : 0;

  return (
    <>
      <canvas id="three" ref={canvasRef} />
      <div id="labels" ref={labelsRef} />
      {status && (
        <div id="loading">
          <div className="ring" />
          <div>{status}</div>
        </div>
      )}
      <header className="glass top">
        <div className="brand">
          <b>입자 가속기 · 양자 충돌 실험실</b>
          <span>상대론적 보리스 적분(Rust → WebAssembly) · 싱크로트론 복사 · 슈뢰딩거 파동 묶음 · 양자 도약</span>
        </div>
        <div className="seg">
          {(Object.keys(MACHINES) as MachineId[]).map((id) => (
            <button key={id} className={id === machine ? "on" : ""} onClick={() => changeMachine(id)}>
              {MACHINES[id].short}
              <small>{id === "lep" ? "LEP 방식" : "테바트론 방식"}</small>
            </button>
          ))}
        </div>
        <div className="toggles">
          <button onClick={() => setPanelOpen((v) => !v)}>{panelOpen ? "수치 숨기기" : "수치 보기"}</button>
          <button onClick={() => setChartOpen((v) => !v)}>{chartOpen ? "그래프 숨기기" : "그래프 보기"}</button>
          <button
            className={chamberOn ? "on" : ""}
            onClick={() => {
              setChamberOn((v) => !v);
              if (!chamberOn && lastEv) setChamberEv(lastEv);
            }}
          >
            안개상자
          </button>
        </div>
      </header>

      {panelOpen && st && (
        <aside className="glass hud">
          <h3>{M.name}</h3>
          <div className="beams">
            <span className="b1">● {M.beam1}</span> ↻ <span className="b2">● {M.beam2}</span> ↺
          </div>
          <table>
            <tbody>
              <tr>
                <td>빔 에너지 E</td>
                <td>
                  <b>{fmt(st.E, 4)}</b> GeV
                </td>
              </tr>
              <tr>
                <td>충돌 에너지 √s</td>
                <td>{fmt(2 * st.E, 4)} GeV</td>
              </tr>
              <tr>
                <td>쌍극 자기장 B</td>
                <td>{fmt(st.B, 4)} T</td>
              </tr>
              <tr>
                <td>로런츠 인자 γ</td>
                <td>{fmt(st.gamma, 4)}</td>
              </tr>
              <tr>
                <td>속력 1 − β</td>
                <td>{(1 - st.beta).toExponential(2)}</td>
              </tr>
              <tr>
                <td>바퀴당 복사 손실 U₀</td>
                <td>{st.u0 * 1e6 >= 1000 ? `${fmt(st.u0 * 1e3)} MeV` : `${fmt(st.u0 * 1e6)} keV`}</td>
              </tr>
              <tr>
                <td>동기 위상 φs</td>
                <td>{((st.phiS * 180) / Math.PI).toFixed(1)}°</td>
              </tr>
              <tr>
                <td>살아 있는 입자</td>
                <td>
                  {st.alive.toLocaleString()} / {st.total.toLocaleString()}
                  {st.lostRecent > 0 && <em className="warn"> −{st.lostRecent}</em>}
                </td>
              </tr>
              <tr>
                <td>화면 바퀴 수</td>
                <td>{st.turns.toFixed(1)}</td>
              </tr>
            </tbody>
          </table>
          <div className={"state " + (st.canKeepUp ? "" : "bad")}>
            {!st.canKeepUp
              ? "RF 가 복사 손실 + 가속을 감당하지 못한다 → 입자를 잃는다 (전압을 올리거나 목표를 낮춘다)"
              : st.ramping
                ? `가속 중 · 목표 ${fmt(eng?.acc.params.eTarget ?? 0, 4)} GeV`
                : "최고 에너지 유지 · 충돌 중"}
          </div>
          <div className="real">
            <b>실제라면</b>
            <div>
              둘레 {(M.circReal / 1000).toFixed(2)} km를 한 바퀴 도는 데 {fmtTime(realTurn)} (초당 {Math.round(st.fRevReal).toLocaleString()} 바퀴)
            </div>
            <div>
              화면 RF 전압은 실제의 {fmt(st.K)}배 → 화면 1바퀴의 가속 = 실제 약 {fmt(st.K)}바퀴 분량 (시간 압축)
            </div>
            <div>지금까지의 가속을 실제로 하면 약 {fmt(realRampTurns)}바퀴 = {fmtTime(realRampTurns * realTurn)}</div>
          </div>
        </aside>
      )}

      <div id="pane" ref={paneRef} className={panelOpen ? "" : "hidden"} />

      <nav className="glass shots">
        {eng?.shots.map((s) => (
          <button key={s.id} className={s.id === shot ? "on" : ""} onClick={() => go(s.id)}>
            {s.name}
          </button>
        ))}
        <button
          className={"fire" + (evState !== "idle" ? " busy" : "")}
          onClick={fire}
          title="지금 두 빔을 충돌시켜 사건 하나를 만든다. 멀리 있으면 충돌점 가까이로 먼저 날아간다. 앞 충돌이 끝나지 않았으면 끝나자마자 일으킨다."
        >
          {evState === "queued" ? "⚡ 다음 충돌 대기" : evState === "busy" ? "⚡ 충돌 중…" : "⚡ 충돌"}
        </button>
      </nav>

      {chartOpen && (
        <section className="glass charts">
          <div className="tabs">
            {TABS.map(([id, name]) => (
              <button key={id} className={id === tab ? "on" : ""} onClick={() => setTab(id)}>
                {name}
              </button>
            ))}
          </div>
          {tab === "mass" && (
            <div className="sub">
              {(["mll", "myy", "m4l"] as const).map((k) => (
                <button key={k} className={k === massKey ? "on" : ""} onClick={() => setMassKey(k)}>
                  {k === "mll" ? "ℓ⁺ℓ⁻" : k === "myy" ? "γγ" : "4ℓ"}
                </button>
              ))}
            </div>
          )}
          <div className="chart" ref={chartRef} style={{ display: tab === "end" ? "none" : "block" }} />
          <div className="endwrap" style={{ display: tab === "end" ? "block" : "none" }}>
            <canvas ref={endRef} className="end" />
            <div className="endnote">
              다발 1개를 빔 방향에서 본 단면 · 가로 = 바깥 방향, 세로 = 위 (1칸 2.5 mm) · 색 = 에너지 편차 δ · {endApi || "불러오는 중"} · 끌어서 돌리기
            </div>
          </div>
        </section>
      )}

      {chamberOn && chamberEv && (
        <div className={"glass chamber" + (chBig ? " big" : "")}>
          <div className="chhead">
            <b>
              충돌 #{chamberEv.n} · {chamberEv.procLabel}
            </b>
            <div className="chbtn">
              <button className={chView === "side" ? "on" : ""} onClick={() => setChView("side")} title="빔이 왼쪽·오른쪽에서 들어와 가운데서 부딪히는 모습">
                옆에서
              </button>
              <button className={chView === "end" ? "on" : ""} onClick={() => setChView("end")} title="빔 방향으로 본 모습 (자기장이 빔과 나란한 실제 검출기와 같다)">
                빔 방향
              </button>
              <button className={chLabels ? "on" : ""} onClick={() => setChLabels((v) => !v)}>
                이름표
              </button>
              <button className={chHold ? "on" : ""} onClick={() => setChHold((v) => !v)} title="다음 충돌이 와도 이 사진을 그대로 둔다">
                고정
              </button>
              <button onClick={() => chamberRef.current?.show(chamberEv)} title="같은 사건을 다시 찍는다 (산란·δ선은 매번 조금 다르다)">
                다시
              </button>
              <button onClick={() => setChBig((v) => !v)}>{chBig ? "작게" : "크게"}</button>
              <button onClick={() => setChamberOn(false)} aria-label="닫기">
                ×
              </button>
            </div>
          </div>
          <canvas ref={chamberCv} className="chcv" />
          <div className="chleg">
            {CH_COLORS.filter((c) => c.key !== "beam" || chView === "side").map((c) => (
              <span key={c.key}>
                <i style={{ background: c.col }} />
                {c.name}
              </span>
            ))}
            <span className="dim">γ·중성자·중성미자는 흔적 없음</span>
          </div>
          <div className="chcap">
            {chamberEv.channel && <span>붕괴 갈래: {chamberEv.channel} · </span>}
            {chamberEv.invisible ? (
              <span>중성미자 쌍은 상자 안에서도 흔적을 남기지 않는다.</span>
            ) : (
              <span>
                대전 비적 {chamberEv.nTracks}개 · ΣE_T {chamberEv.sumEt.toFixed(0)} GeV
                {chamberEv.masses.mll ? ` · m(ℓℓ) ${chamberEv.masses.mll.toFixed(1)} GeV` : ""}
                {chamberEv.masses.myy ? ` · m(γγ) ${chamberEv.masses.myy.toFixed(1)} GeV` : ""}
                {chamberEv.masses.m4l ? ` · m(4ℓ) ${chamberEv.masses.m4l.toFixed(1)} GeV` : ""}
              </span>
            )}
            <small>
              액체 수소 거품상자를 흉내 낸 사진(입자마다 색을 달리 칠했다): 자기장 3 T 속에서 양전하는 시계 방향, 음전하는 반대로 휜다. 느린 입자일수록 작게 감기고 조금 굵다(이온화 ∝ 1/β²). 작은 소용돌이는 δ선(튕겨 나온 전자), V 자는 광자가 바꾼 전자쌍(보기 쉽게 변환 거리를 줄였다), 꺾임은 π·K 붕괴, 별 모양은 핵 충돌. 크기는 실제 검출기보다 훨씬 작게(가로 3 m) 줄였다.
            </small>
          </div>
        </div>
      )}

      {toast && (
        <div className="glass toast" key={toast.n}>
          <b>
            충돌 #{toast.n} · {toast.procLabel}
          </b>
          {toast.channel && <span>양자 도약으로 정해진 붕괴 갈래: {toast.channel}</span>}
          {toast.invisible ? (
            <span>중성미자 쌍은 검출기와 거의 반응하지 않아 아무 흔적도 남기지 않는다. Z 공명 폭으로만 셀 수 있다.</span>
          ) : (
            <span>
              대전 비적 {toast.nTracks}개 · 열량계 탑 {toast.nTowers}개 · ΣE_T {toast.sumEt.toFixed(0)} GeV
              {toast.met > 5 && ` · 사라진 E_T ${toast.met.toFixed(0)} GeV`}
            </span>
          )}
          {toast.tauL?.length > 0 && <span>τ 비행 거리 {toast.tauL.map((L) => (L * 1000).toFixed(2) + " mm").join(" · ")} (cτ = 87 μm × βγ)</span>}
          {toast.masses.mll && <span>m(ℓℓ) = {toast.masses.mll.toFixed(1)} GeV</span>}
          {toast.masses.myy && <span>m(γγ) = {toast.masses.myy.toFixed(1)} GeV</span>}
          {toast.masses.m4l && <span>m(4ℓ) = {toast.masses.m4l.toFixed(1)} GeV</span>}
        </div>
      )}

      <div className="legend glass">
        <span className="k e">전자</span>
        <span className="k mu">뮤온</span>
        <span className="k g">광자</span>
        <span className="k h">하드론</span>
        <span className="k nu">사라진 에너지</span>
        <span className="k em">전자기 탑</span>
        <span className="k had">하드론 탑</span>
      </div>
    </>
  );
}
