// 빔 그리기: 입자 점 · 다발 빛무리 · 다발을 따라다니는 점광원 · 유리벽 산란광 입력
import * as THREE from "three";
import type { Accelerator } from "../sim/accelerator";
import type { MachineScene } from "./machine";
import { BEAM_Y } from "../sim/geometry";

const vert = /* glsl */ `
attribute vec4 aP;      // x, y, z, δ (δ < -5 → 잃은 입자)
attribute float aBeam;  // 0 = 빔 1, 1 = 빔 2
uniform float uSize;
uniform float uPix;
varying vec3 vCol;
varying float vA;
void main() {
  if (aP.w < -5.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
  vec3 p = vec3(aP.x, aP.y + ${BEAM_Y.toFixed(3)}, aP.z);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  float s = uSize * uPix / max(-mv.z, 0.05);
  gl_PointSize = clamp(s, 1.6, 12.0);
  vA = clamp(s / 1.6, 0.35, 1.0);
  vec3 c1 = vec3(1.0, 0.62, 0.25), c2 = vec3(0.3, 0.78, 1.0);
  vec3 base = mix(c1, c2, aBeam);
  // 에너지 편차: 높으면 흰색 쪽, 낮으면 붉은 쪽 (δ ~ 1e-3 규모)
  float d = clamp(aP.w * 900.0, -1.0, 1.0);
  vCol = mix(base, d > 0.0 ? vec3(1.0) : vec3(1.0, 0.25, 0.15), abs(d) * 0.55);
}`;
const frag = /* glsl */ `
varying vec3 vCol;
varying float vA;
void main() {
  vec2 q = gl_PointCoord - 0.5;
  float r = length(q);
  if (r > 0.5) discard;
  float a = smoothstep(0.5, 0.0, r);
  gl_FragColor = vec4(vCol * (0.5 + 1.5 * a * a), a * vA);
}`;

export class BeamView {
  points: THREE.Points;
  geo: THREE.BufferGeometry;
  attr: THREE.BufferAttribute;
  glows: THREE.Sprite[] = [];
  lights: THREE.PointLight[] = [];
  centroids: { n: number; p: THREE.Vector3 }[] = [];
  private mat: THREE.ShaderMaterial;
  glowTex: THREE.Texture;

  constructor(private scene: THREE.Scene, private acc: Accelerator, private machine: MachineScene) {
    this.geo = new THREE.BufferGeometry();
    this.attr = new THREE.BufferAttribute(new Float32Array(4), 4);
    this.geo.setAttribute("aP", this.attr);
    this.geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    this.mat = new THREE.ShaderMaterial({
      vertexShader: vert,
      fragmentShader: frag,
      uniforms: { uSize: { value: 0.035 }, uPix: { value: 600 } },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.points = new THREE.Points(this.geo, this.mat);
    this.points.frustumCulled = false;
    this.points.renderOrder = 10;
    scene.add(this.points);
    this.glowTex = makeGlowTexture();
    for (let b = 0; b < 8; b++) {
      const sp = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: this.glowTex, color: b < 4 ? 0xffa050 : 0x58c8ff, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.55 }),
      );
      sp.scale.set(1.1, 1.1, 1);
      sp.renderOrder = 9;
      scene.add(sp);
      this.glows.push(sp);
      this.centroids.push({ n: 0, p: new THREE.Vector3() });
    }
    for (let i = 0; i < 3; i++) {
      const l = new THREE.PointLight(0xffb070, 0, 7, 2);
      scene.add(l);
      this.lights.push(l);
    }
  }

  /** 입자 수가 바뀌면 버퍼를 새로 */
  rebuild() {
    const n = this.acc.total;
    this.attr = new THREE.BufferAttribute(new Float32Array(n * 4), 4);
    this.attr.setUsage(THREE.DynamicDrawUsage);
    this.geo.setAttribute("aP", this.attr);
    this.geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    const beam = new Float32Array(n);
    const half = n / 2;
    for (let i = half; i < n; i++) beam[i] = 1;
    this.geo.setAttribute("aBeam", new THREE.BufferAttribute(beam, 1));
    this.geo.setDrawRange(0, n);
  }

  update(camera: THREE.PerspectiveCamera, height: number, visible: boolean) {
    this.points.visible = visible;
    (this.attr.array as Float32Array).set(this.acc.positions.subarray(0, this.attr.array.length));
    this.attr.needsUpdate = true;
    this.mat.uniforms.uPix.value = height / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const ub = this.machine.glassUniforms.uBunch.value;
    const cam = camera.position;
    const order: number[] = [];
    for (let b = 0; b < 8; b++) {
      const c = this.acc.bunchCentroid(b);
      const C = this.centroids[b];
      C.n = c.n;
      C.p.set(c.x, c.y + BEAM_Y, c.z);
      const g = this.glows[b];
      g.visible = visible && c.n > 0;
      g.position.copy(C.p);
      const f = c.n / Math.max(1, this.acc.params.perBunch);
      // 카메라 바로 앞 다발의 빛무리는 흐리게 (다발 타고 달리기에서 화면을 덮지 않게)
      const dc = C.p.distanceTo(camera.position);
      const near = Math.min(1, Math.max(0.12, (dc - 2) / 14));
      g.material.opacity = (0.15 + 0.3 * f) * near;
      ub[b].set(C.p.x, C.p.y, C.p.z, c.n > 0 ? 0.4 + 1.6 * f : 0);
      if (c.n > 0) order.push(b);
    }
    // 카메라에서 가까운 다발 3개에 실제 점광원
    order.sort((a, b) => this.centroids[a].p.distanceToSquared(cam) - this.centroids[b].p.distanceToSquared(cam));
    this.lights.forEach((l, i) => {
      const b = order[i];
      if (b === undefined || !visible) {
        l.intensity = 0;
        return;
      }
      l.position.copy(this.centroids[b].p);
      l.color.set(b < 4 ? 0xffa860 : 0x6cc8ff);
      const dc = this.centroids[b].p.distanceTo(cam);
      l.intensity = 3.2 * Math.min(1, Math.max(0.25, (dc - 1.5) / 10));
    });
  }
}

export function makeGlowTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.2, "rgba(255,255,255,0.55)");
  grd.addColorStop(0.5, "rgba(255,255,255,0.12)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
