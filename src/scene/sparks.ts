// GPGPU 입자 (GPUComputationRenderer): 위치·속도를 부동소수 텍스처(FBO)에 두고 GPU 가 매 프레임 갱신한다.
// 종류: 0 전자기 샤워, 1 하드론 샤워, 2 싱크로트론 광자, 3 빔 손실 불꽃, 4 체렌코프 광자, 5 제트 반짝임
import * as THREE from "three";
import { GPUComputationRenderer, type Variable } from "three/addons/misc/GPUComputationRenderer.js";

const W = 256,
  Hh = 128;
export const SPARK_CAPACITY = W * Hh;

const velShader = /* glsl */ `
uniform sampler2D tSpawnA;
uniform sampler2D tSpawnB;
uniform float uDt;
uniform vec3 uIP;
uniform float uBsol;
void main() {
  vec2 uv = gl_FragCoord.xy / resolution.xy;
  vec4 p = texture2D(texturePos, uv);
  vec4 v = texture2D(textureVel, uv);
  vec4 sa = texture2D(tSpawnA, uv);
  vec4 sb = texture2D(tSpawnB, uv);
  if (sa.w != v.w) { gl_FragColor = vec4(sb.xyz, sa.w); return; }
  float type = floor(sb.w / 1000.0);
  vec3 vel = v.xyz;
  if (type < 0.5) {            // 전자기 샤워: 빨리 멈춤
    vel *= exp(-uDt * 5.5);
  } else if (type < 1.5) {     // 하드론 샤워: 조금 덜 멈춤, 조금 처짐
    vel *= exp(-uDt * 3.2);
    vel.y -= 0.6 * uDt;
  } else if (type < 2.5) {     // 싱크로트론 광자: 곧게
  } else if (type < 3.5) {     // 손실 불꽃: 중력 + 바닥 튕김
    vel *= exp(-uDt * 0.8);
    vel.y -= 9.8 * uDt;
    if (p.y < 0.02 && vel.y < 0.0) vel.y *= -0.35;
  } else if (type < 4.5) {     // 체렌코프 광자: 곧게
  } else {                     // 제트 반짝임: 솔레노이드 안에서 빔 축(x) 둘레로 감김
    vec3 d = p.xyz - uIP;
    float r = length(d.yz);
    if (r < 3.0 && abs(d.x) < 6.5) {
      float w = uBsol * uDt * (fract(sb.w * 0.5) > 0.25 ? 1.0 : -1.0);
      float c = cos(w), s = sin(w);
      vel.yz = vec2(c * vel.y - s * vel.z, s * vel.y + c * vel.z);
    }
    vel *= exp(-uDt * 1.2);
  }
  gl_FragColor = vec4(vel, v.w);
}`;

const posShader = /* glsl */ `
uniform sampler2D tSpawnA;
uniform float uDt;
void main() {
  vec2 uv = gl_FragCoord.xy / resolution.xy;
  vec4 p = texture2D(texturePos, uv);
  vec4 v = texture2D(textureVel, uv);
  vec4 sa = texture2D(tSpawnA, uv);
  if (sa.w != v.w) { gl_FragColor = vec4(sa.xyz, 0.0); return; }
  gl_FragColor = vec4(p.xyz + v.xyz * uDt, p.w + uDt);
}`;

const renderVert = /* glsl */ `
uniform sampler2D tPos;
uniform sampler2D tSpawnB;
uniform float uPix;
attribute vec2 aUV;
varying vec3 vCol;
varying float vA;
void main() {
  vec4 p = texture2D(tPos, aUV);
  vec4 sb = texture2D(tSpawnB, aUV);
  float type = floor(sb.w / 1000.0);
  float life = mod(sb.w, 1000.0);
  float age = p.w;
  if (life <= 0.0 || age > life) { gl_Position = vec4(2.0); gl_PointSize = 0.0; vA = 0.0; return; }
  vec4 mv = modelViewMatrix * vec4(p.xyz, 1.0);
  gl_Position = projectionMatrix * mv;
  float f = 1.0 - age / life;
  float size = type < 0.5 ? 0.05 : type < 1.5 ? 0.07 : type < 2.5 ? 0.04 : type < 3.5 ? 0.03 : type < 4.5 ? 0.025 : 0.045;
  gl_PointSize = clamp(size * uPix / max(-mv.z, 0.05), 1.2, 22.0);
  vCol = type < 0.5 ? vec3(0.55, 0.95, 1.0) : type < 1.5 ? vec3(1.0, 0.55, 0.18) : type < 2.5 ? vec3(0.8, 0.7, 1.0)
       : type < 3.5 ? vec3(1.0, 0.42, 0.12) : type < 4.5 ? vec3(0.35, 0.55, 1.0) : vec3(1.0, 0.9, 0.55);
  vA = f * f * (type > 1.5 && type < 2.5 ? 0.9 : 1.0);
}`;
const renderFrag = /* glsl */ `
varying vec3 vCol;
varying float vA;
void main() {
  vec2 q = gl_PointCoord - 0.5;
  float r = length(q);
  if (r > 0.5) discard;
  float a = smoothstep(0.5, 0.0, r);
  gl_FragColor = vec4(vCol * (0.8 + 2.5 * a * a), a * vA);
}`;

export interface SparkSpawn {
  o: THREE.Vector3;
  v: THREE.Vector3;
  type: number;
  life: number;
  charge?: number;
}

export class Sparks {
  gpu: GPUComputationRenderer;
  posVar: Variable;
  velVar: Variable;
  spawnA: THREE.DataTexture;
  spawnB: THREE.DataTexture;
  points: THREE.Points;
  private head = 0;
  private stamp = 1;
  private dirty = false;
  supported = true;

  constructor(renderer: THREE.WebGLRenderer, scene: THREE.Scene) {
    this.gpu = new GPUComputationRenderer(W, Hh, renderer);
    const p0 = this.gpu.createTexture();
    const v0 = this.gpu.createTexture();
    const pa = p0.image.data as Float32Array;
    for (let i = 0; i < pa.length; i += 4) {
      pa[i + 1] = -1000;
      pa[i + 3] = 1e6;
    }
    this.posVar = this.gpu.addVariable("texturePos", posShader, p0);
    this.velVar = this.gpu.addVariable("textureVel", velShader, v0);
    this.gpu.setVariableDependencies(this.posVar, [this.posVar, this.velVar]);
    this.gpu.setVariableDependencies(this.velVar, [this.posVar, this.velVar]);
    this.spawnA = new THREE.DataTexture(new Float32Array(W * Hh * 4), W, Hh, THREE.RGBAFormat, THREE.FloatType);
    this.spawnB = new THREE.DataTexture(new Float32Array(W * Hh * 4), W, Hh, THREE.RGBAFormat, THREE.FloatType);
    this.spawnA.needsUpdate = this.spawnB.needsUpdate = true;
    const common = { tSpawnA: { value: this.spawnA }, tSpawnB: { value: this.spawnB }, uDt: { value: 0.016 } };
    Object.assign(this.posVar.material.uniforms, common);
    Object.assign(this.velVar.material.uniforms, common, { uIP: { value: new THREE.Vector3() }, uBsol: { value: 2.2 } });
    const err = this.gpu.init();
    if (err) {
      console.warn("GPGPU 사용 불가:", err);
      this.supported = false;
    }
    const geo = new THREE.BufferGeometry();
    const uvs = new Float32Array(W * Hh * 2);
    for (let j = 0; j < Hh; j++)
      for (let i = 0; i < W; i++) {
        const k = (j * W + i) * 2;
        uvs[k] = (i + 0.5) / W;
        uvs[k + 1] = (j + 0.5) / Hh;
      }
    geo.setAttribute("aUV", new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(W * Hh * 3), 3));
    const mat = new THREE.ShaderMaterial({
      vertexShader: renderVert,
      fragmentShader: renderFrag,
      uniforms: { tPos: { value: null }, tSpawnB: { value: this.spawnB }, uPix: { value: 600 } },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.points = new THREE.Points(geo, mat);
    this.points.frustumCulled = false;
    this.points.renderOrder = 12;
    scene.add(this.points);
  }

  setIP(p: THREE.Vector3) {
    (this.velVar.material.uniforms.uIP.value as THREE.Vector3).copy(p);
  }

  spawn(list: SparkSpawn[]) {
    if (!this.supported || !list.length) return;
    const A = this.spawnA.image.data as unknown as Float32Array;
    const B = this.spawnB.image.data as unknown as Float32Array;
    for (const s of list) {
      const k = this.head * 4;
      this.head = (this.head + 1) % SPARK_CAPACITY;
      A[k] = s.o.x;
      A[k + 1] = s.o.y;
      A[k + 2] = s.o.z;
      A[k + 3] = this.stamp++;
      B[k] = s.v.x;
      B[k + 1] = s.v.y;
      B[k + 2] = s.v.z;
      B[k + 3] = Math.floor(s.type) * 1000 + Math.min(999, s.life) + (s.charge && s.charge < 0 ? 0 : 0);
      if (this.stamp > 1.6e7) this.stamp = 1;
    }
    this.dirty = true;
  }

  /** 한 점에서 퍼지는 불꽃 묶음 */
  burst(o: THREE.Vector3, dir: THREE.Vector3 | null, n: number, speed: number, spread: number, type: number, life: number) {
    const list: SparkSpawn[] = [];
    for (let i = 0; i < n; i++) {
      const r = new THREE.Vector3(gauss(), gauss(), gauss()).multiplyScalar(spread);
      const v = dir ? dir.clone().multiplyScalar(speed * (0.4 + Math.random() * 0.9)).add(r.multiplyScalar(speed)) : r.multiplyScalar(speed);
      list.push({ o: o.clone(), v, type, life: life * (0.5 + Math.random() * 0.8) });
    }
    this.spawn(list);
  }

  update(dt: number, camera: THREE.PerspectiveCamera, height: number) {
    if (!this.supported) return;
    if (this.dirty) {
      this.spawnA.needsUpdate = true;
      this.spawnB.needsUpdate = true;
      this.dirty = false;
    }
    const d = Math.min(dt, 0.05);
    this.posVar.material.uniforms.uDt.value = d;
    this.velVar.material.uniforms.uDt.value = d;
    this.gpu.compute();
    const m = this.points.material as THREE.ShaderMaterial;
    m.uniforms.tPos.value = this.gpu.getCurrentRenderTarget(this.posVar).texture;
    m.uniforms.uPix.value = height / (2 * Math.tan((camera.fov * Math.PI) / 360));
  }
}

export function gauss() {
  let u = 0,
    v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
