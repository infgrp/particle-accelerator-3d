// τ 붕괴 꼭짓점 확대창: 충돌점 둘레 몇 mm 를 축척대로 키워 2D 로 그린다.
// 검출기 그림(가로 14 m)에서 2 mm 는 한 화소도 안 되므로, 화면 카메라와 같은 방향에서 본 확대 투영을 따로 그린다.
import * as THREE from "three";
import { KIND_COL, type EventView, type EvParticle } from "./detector";

interface TauVtx {
  v: THREE.Vector3; // 붕괴 꼭짓점 [m] (충돌점 기준)
  q: number; // τ 전하 (딸 입자 전하의 합)
  kids: EvParticle[];
}

const css = (c: number) => "#" + c.toString(16).padStart(6, "0");
const NAME: Record<number, string> = { 11: "e", 13: "μ", 211: "π", 321: "K", 22: "γ", 12: "ν", 14: "ν", 16: "ν" };

export class VertexZoom {
  canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private taus: TauVtx[] = [];
  private size = 300;
  private qInv = new THREE.Quaternion();

  constructor(parent: HTMLElement) {
    this.canvas = document.createElement("canvas");
    this.canvas.className = "glass vzoom";
    this.canvas.style.display = "none";
    parent.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d")!;
  }

  /** 새 사건: τ 붕괴 꼭짓점(충돌점이 아닌 생성 꼭짓점)별로 딸 입자를 묶는다 */
  setEvent(ev: EventView | null) {
    this.taus = [];
    if (!ev) return;
    for (const p of ev.particles) {
      if (p.v.lengthSq() < 1e-14) continue;
      let t = this.taus.find((x) => x.v.distanceToSquared(p.v) < 1e-14);
      if (!t) this.taus.push((t = { v: p.v.clone(), q: 0, kids: [] }));
      t.kids.push(p);
      t.q += p.q;
    }
  }

  /** 매 프레임: 가까이에서 τ 사건을 볼 때만 보인다. t = 사건 시작 뒤 시간 [s] */
  update(camera: THREE.PerspectiveCamera, show: boolean, t: number, ipDist: number) {
    const on = show && this.taus.length > 0;
    this.canvas.style.display = on ? "block" : "none";
    if (!on) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const S = this.size;
    if (this.canvas.width !== S * dpr || this.canvas.height !== S * dpr) {
      this.canvas.width = this.canvas.height = S * dpr;
      this.canvas.style.width = this.canvas.style.height = S + "px";
    }
    const g = this.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, S, S);
    // 화면 카메라와 같은 방향에서 본 직교 투영
    this.qInv.copy(camera.quaternion).invert();
    const tmp = new THREE.Vector3();
    // 배율은 화면에 투영된 꼭짓점 거리로 정한다 (시선 방향으로 날아간 τ 는 짧아 보이므로 3D 거리의 35 % 아래로는 줄이지 않음)
    const maxL = Math.max(...this.taus.map((x) => x.v.length()), 2e-4);
    const maxP = Math.max(...this.taus.map((x) => Math.hypot(tmp.copy(x.v).applyQuaternion(this.qInv).x, tmp.y)), 0.35 * maxL);
    const k = (S * 0.34) / maxP; // 화소 / m
    const cx = S / 2,
      cy = S / 2 + 10;
    const P = (d: THREE.Vector3): [number, number] => {
      tmp.copy(d).applyQuaternion(this.qInv);
      return [cx + tmp.x * k, cy - tmp.y * k];
    };
    // 그림 영역 (제목 띠와 축척 막대 띠를 비워 둔다)
    g.save();
    g.beginPath();
    g.rect(0, 44, S, S - 44 - 30);
    g.clip();
    // 빔 축 (x)
    g.setLineDash([4, 4]);
    g.strokeStyle = "rgba(150,180,220,0.45)";
    g.lineWidth = 1;
    const a = P(new THREE.Vector3(-30 * maxL, 0, 0)),
      b = P(new THREE.Vector3(30 * maxL, 0, 0));
    g.beginPath();
    g.moveTo(a[0], a[1]);
    g.lineTo(b[0], b[1]);
    g.stroke();
    g.setLineDash([]);
    // 시간 진행: τ 가 날아가는 0.7 초, 그 뒤 딸 입자가 뻗는다
    const fT = Math.min(1, Math.max(0, t / 0.7));
    const fK = Math.min(1, Math.max(0, (t - 0.7) / 0.8));
    // 충돌점
    g.strokeStyle = "#ffffff";
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(cx - 5, cy);
    g.lineTo(cx + 5, cy);
    g.moveTo(cx, cy - 5);
    g.lineTo(cx, cy + 5);
    g.stroke();
    g.font = "11px Pretendard, 'Noto Sans KR', sans-serif";
    g.fillStyle = "rgba(230,240,255,0.85)";
    g.fillText("충돌점", cx + 6, cy + 14);
    for (const tau of this.taus) {
      const [vx, vy] = P(tau.v);
      // 딸 입자 (꼭짓점에서 곧게: 몇 mm 안에서 휨은 μm 아래)
      if (fK > 0)
        for (const kd of tau.kids) {
          const len = 4 * maxP * fK;
          const e = P(tau.v.clone().addScaledVector(kd.p.clone().normalize(), len));
          const invisible = kd.kind === "nu" || kd.q === 0;
          g.setLineDash(invisible ? [3, 4] : []);
          g.strokeStyle = css(KIND_COL[kd.kind]);
          g.globalAlpha = kd.kind === "nu" ? 0.55 : 1;
          g.lineWidth = kd.q !== 0 ? 2 : 1.2;
          g.beginPath();
          g.moveTo(vx, vy);
          g.lineTo(e[0], e[1]);
          g.stroke();
          g.globalAlpha = 1;
          if (kd.q !== 0 && fK > 0.6) {
            g.fillStyle = css(KIND_COL[kd.kind]);
            const nm = (NAME[Math.abs(kd.pdg)] ?? "h") + (kd.q > 0 ? "⁺" : "⁻");
            g.fillText(nm, e[0] + 3, e[1] - 3);
          }
        }
      g.setLineDash([]);
      // τ 비행
      const [tx, ty] = [cx + (vx - cx) * fT, cy + (vy - cy) * fT];
      g.strokeStyle = "#ffcf6b";
      g.lineWidth = 2.5;
      g.beginPath();
      g.moveTo(cx, cy);
      g.lineTo(tx, ty);
      g.stroke();
      if (fT >= 1) {
        // 꼭짓점: 도착 순간 번쩍
        const pulse = Math.max(0, 1 - (t - 0.7) / 0.6);
        g.fillStyle = "#ffcf6b";
        g.beginPath();
        g.arc(vx, vy, 4 + 6 * pulse, 0, 2 * Math.PI);
        g.fill();
        g.fillStyle = "#fff4d6";
        g.font = "bold 12px Pretendard, 'Noto Sans KR', sans-serif";
        g.fillText(`τ${tau.q > 0 ? "⁺" : "⁻"} ${(tau.v.length() * 1000).toFixed(2)} mm`, vx + 8, vy + 4);
        g.font = "11px Pretendard, 'Noto Sans KR', sans-serif";
      }
    }
    g.restore();
    // 제목과 축척 막대
    g.fillStyle = "#e6f0ff";
    g.font = "bold 13px Pretendard, 'Noto Sans KR', sans-serif";
    g.fillText("τ 붕괴 꼭짓점 확대", 12, 20);
    g.font = "11px Pretendard, 'Noto Sans KR', sans-serif";
    g.fillStyle = "rgba(200,215,240,0.8)";
    g.fillText("화면과 같은 방향에서 본 모습 · 거리는 3D 실제 거리", 12, 36);
    const nice = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20].map((x) => x * 1e-3);
    const bar = nice.reduce((best, x) => (x * k <= S * 0.32 ? x : best), nice[0]);
    const bx = 14,
      by = S - 16;
    g.strokeStyle = "#e6f0ff";
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(bx, by);
    g.lineTo(bx + bar * k, by);
    g.moveTo(bx, by - 4);
    g.lineTo(bx, by + 4);
    g.moveTo(bx + bar * k, by - 4);
    g.lineTo(bx + bar * k, by + 4);
    g.stroke();
    g.fillStyle = "#e6f0ff";
    g.fillText(bar >= 1e-3 ? `${bar * 1000} mm` : `${Math.round(bar * 1e6)} μm`, bx + bar * k + 6, by + 4);
    g.fillStyle = "rgba(200,215,240,0.75)";
    // 본 화면에서 충돌점 거리의 1 m 가 차지하는 화소와 비교한 배율
    const mainK = window.innerHeight / (2 * ipDist * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    const mag = k / mainK;
    const magTxt = `× ${mag >= 100 ? Math.round(mag / 10) * 10 : mag.toFixed(0)} 확대`;
    g.fillText(magTxt, S - 12 - g.measureText(magTxt).width, by + 4);
  }
}
