// 양자 충돌 장면: 슈뢰딩거 방정식(분할 연산자, Python 사전 계산)으로 얻은 두 입자의 파동 묶음을
// 빔 축 둘레로 돌려 부피 구름으로 그린다 (광선 행진). 위상 → 색, 밀도 → 밝기, 가장자리 프레넬.
// 측정 순간 각도 분포에서 방향 하나를 뽑아 구름이 그 점으로 붕괴하고, 중간 보손이 빛나다가 붕괴한다.
import * as THREE from "three";

export interface WaveMeta {
  frames: number;
  n: number;
  halfWidth: number;
  angular: number[];
}

export interface DecayInfo {
  name: string;
  gammaGeV: number;
  lifetime_s: number;
  channels: string[];
  br: number[];
  t: number[];
  pX: number[];
  pC: number[][];
  jumps: [number, number][];
  mcFraction: number[];
}

const vert = /* glsl */ `
varying vec3 vLocal;
varying vec3 vCamLocal;
uniform mat4 uInvModel;
void main() {
  vLocal = position;
  vCamLocal = (uInvModel * vec4(cameraPosition, 1.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const frag = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D uWave;
uniform float uFrame;     // 0..1 (시간)
uniform float uGain;
uniform float uCollapse;  // 0..1
uniform vec3 uCollapseDir; // 국소 좌표 (x = 빔 축)
uniform float uOpacity;
varying vec3 vLocal;
varying vec3 vCamLocal;

vec3 hue(float h) {
  vec3 k = vec3(0.0, 2.0/3.0, 1.0/3.0);
  return clamp(abs(fract(h + k) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

vec2 sampleWave(vec3 p) {
  // p ∈ [-1,1]^3 국소: x = 빔 축, 반지름 r = |yz| → 격자의 (X = x, Y = r)
  float r = length(p.yz);
  if (r > 1.0) return vec2(0.0);
  // 텍스처: u ↔ Y(가로), v ↔ X(빔), w ↔ 프레임
  vec3 uvw = vec3(0.5 + 0.5 * r, 0.5 + 0.5 * p.x, uFrame);
  return texture(uWave, uvw).rg;
}

void main() {
  vec3 ro = vCamLocal;
  vec3 rd = normalize(vLocal - vCamLocal);
  // 상자 [-1,1]^3 교차
  vec3 inv = 1.0 / rd;
  vec3 t0 = (-1.0 - ro) * inv, t1 = (1.0 - ro) * inv;
  vec3 tmin = min(t0, t1), tmax = max(t0, t1);
  float tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
  float tf = min(min(tmax.x, tmax.y), tmax.z);
  if (tf <= tn) discard;
  const int STEPS = 96;
  float dt = (tf - tn) / float(STEPS);
  vec3 col = vec3(0.0);
  float a = 0.0;
  float t = tn + dt * 0.5;
  for (int i = 0; i < STEPS; i++) {
    vec3 p = ro + rd * t;
    vec2 w = sampleWave(p);
    float d = w.r * w.r;
    // 붕괴: 밀도를 뽑힌 방향의 점 하나로 모은다
    if (uCollapse > 0.0) {
      float dist = length(p - uCollapseDir * 0.55);
      float spot = exp(-dist * dist / (0.002 + 0.2 * (1.0 - uCollapse) * (1.0 - uCollapse)));
      d = mix(d, spot * 1.4, smoothstep(0.0, 0.6, uCollapse));
    }
    if (d > 0.004) {
      // 위상 → 색 (파면 줄무늬), 밀도가 아주 높은 곳만 살짝 희게
      vec3 c = mix(hue(w.g), vec3(1.0), 0.25 * d * d);
      float da = d * uGain * dt;
      col += (1.0 - a) * c * da * 1.1;
      a += (1.0 - a) * da * 0.9;
      if (a > 0.97) break;
    }
    t += dt;
  }
  // 프레넬 테두리 (확률 거품의 유리 막)
  float r = length(vLocal.yz);
  gl_FragColor = vec4(col, a) * uOpacity;
  if (gl_FragColor.a < 0.002) discard;
}`;

const bubbleFrag = /* glsl */ `
uniform float uOpacity;
uniform vec3 uColor;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 3.0);
  gl_FragColor = vec4(uColor * (0.15 + 1.6 * f), (0.04 + 0.7 * f) * uOpacity);
}`;
const bubbleVert = /* glsl */ `
varying vec3 vN;
varying vec3 vV;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vN = normalize(mat3(modelMatrix) * normal);
  vV = cameraPosition - wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;

export class QuantumView {
  group = new THREE.Group();
  meta: WaveMeta | null = null;
  decay: Record<string, DecayInfo> = {};
  private mat: THREE.ShaderMaterial | null = null;
  private box: THREE.Mesh | null = null;
  private bubble: THREE.Mesh;
  private boson: THREE.Mesh;
  private bosonLight: THREE.PointLight;
  private cdf: number[] = [];
  /** 진행 상태 */
  phase: "idle" | "wave" | "collapse" | "boson" | "done" = "idle";
  time = 0;
  waveDur = 3.4;
  collapseDur = 0.9;
  bosonDur = 1.2;
  sampledAngle = 0;
  bosonName = "";
  channel = -1;
  onCollapse: ((angle: number) => void) | null = null;
  onDecay: ((channel: number) => void) | null = null;

  constructor(scene: THREE.Scene, public center: THREE.Vector3, public half = 2.4) {
    this.group.position.copy(center);
    scene.add(this.group);
    this.group.visible = false;
    this.bubble = new THREE.Mesh(
      new THREE.SphereGeometry(1, 48, 32),
      new THREE.ShaderMaterial({
        vertexShader: bubbleVert,
        fragmentShader: bubbleFrag,
        uniforms: { uOpacity: { value: 0 }, uColor: { value: new THREE.Color(0x7fc8ff) } },
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    this.bubble.scale.setScalar(half * 1.02);
    this.group.add(this.bubble);
    this.boson = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 24),
      new THREE.ShaderMaterial({
        vertexShader: bubbleVert,
        fragmentShader: bubbleFrag,
        uniforms: { uOpacity: { value: 0 }, uColor: { value: new THREE.Color(0xffd27a) } },
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    this.group.add(this.boson);
    this.bosonLight = new THREE.PointLight(0xffd27a, 0, 10, 1.4);
    this.group.add(this.bosonLight);
  }

  async load(base: string) {
    const [meta, bin, decay] = await Promise.all([
      fetch(base + "data/wave.json").then((r) => r.json()),
      fetch(base + "data/wave.bin").then((r) => r.arrayBuffer()),
      fetch(base + "data/decay.json").then((r) => r.json()),
    ]);
    this.meta = meta;
    this.decay = decay;
    const n = meta.n;
    const tex = new THREE.Data3DTexture(new Uint8Array(bin), n, n, meta.frames);
    tex.format = THREE.RGFormat;
    tex.type = THREE.UnsignedByteType;
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
    tex.unpackAlignment = 1;
    tex.needsUpdate = true;
    this.mat = new THREE.ShaderMaterial({
      vertexShader: vert,
      fragmentShader: frag,
      uniforms: {
        uWave: { value: tex },
        uFrame: { value: 0 },
        uGain: { value: 40 },
        uCollapse: { value: 0 },
        uCollapseDir: { value: new THREE.Vector3(1, 0, 0) },
        uOpacity: { value: 1 },
        uInvModel: { value: new THREE.Matrix4() },
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      side: THREE.BackSide,
      blending: THREE.NormalBlending,
    });
    this.box = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), this.mat);
    this.box.scale.setScalar(this.half);
    this.box.renderOrder = 30;
    this.box.frustumCulled = false;
    this.group.add(this.box);
    let acc = 0;
    this.cdf = meta.angular.map((v: number) => (acc += v));
  }

  /** 각도 분포에서 방향 하나를 뽑는다 (측정) */
  sampleAngle() {
    const u = Math.random() * (this.cdf[this.cdf.length - 1] || 1);
    let k = this.cdf.findIndex((c) => c >= u);
    if (k < 0) k = this.cdf.length - 1;
    const nb = this.cdf.length;
    return -Math.PI + ((k + Math.random()) * 2 * Math.PI) / nb;
  }

  /** 보손 붕괴 갈래를 QuTiP 양자 도약 기록에서 뽑는다 */
  pickJump(boson: string): { t: number; ch: number } | null {
    const d = this.decay[boson];
    if (!d || !d.jumps.length) return null;
    const j = d.jumps[Math.floor(Math.random() * d.jumps.length)];
    return { t: j[0], ch: j[1] };
  }

  start(boson: string, channel: number) {
    if (!this.mat) return;
    this.phase = "wave";
    this.time = 0;
    this.group.visible = true;
    this.bosonName = boson;
    this.channel = channel;
    this.sampledAngle = this.sampleAngle();
    // 국소 좌표: x = 빔 축, 뽑힌 각은 (x, 반지름) 평면에서. 방위각은 무작위로 돌린다
    const az = Math.random() * Math.PI * 2;
    const a = this.sampledAngle;
    this.mat.uniforms.uCollapseDir.value.set(Math.cos(a), Math.sin(a) * Math.cos(az), Math.sin(a) * Math.sin(az));
    this.mat.uniforms.uCollapse.value = 0;
    this.mat.uniforms.uOpacity.value = 0;
    (this.boson.material as THREE.ShaderMaterial).uniforms.uOpacity.value = 0;
    const col = boson === "H" ? 0x9cff9c : boson === "Z" ? 0xffd27a : 0xff9cf0;
    (this.boson.material as THREE.ShaderMaterial).uniforms.uColor.value.set(col);
    this.bosonLight.color.set(col);
  }

  stop() {
    this.phase = "idle";
    this.group.visible = false;
  }

  get busy() {
    return this.phase !== "idle" && this.phase !== "done";
  }

  update(dt: number) {
    if (!this.mat || this.phase === "idle") return;
    this.time += dt;
    const u = this.mat.uniforms;
    this.group.updateMatrixWorld();
    u.uInvModel.value.copy(this.box!.matrixWorld).invert();
    const bub = (this.bubble.material as THREE.ShaderMaterial).uniforms;
    const bos = (this.boson.material as THREE.ShaderMaterial).uniforms;
    if (this.phase === "wave") {
      const f = Math.min(1, this.time / this.waveDur);
      u.uFrame.value = 0.5 / 72 + f * (1 - 1 / 72);
      u.uOpacity.value = Math.min(1, this.time / 0.4);
      bub.uOpacity.value = 0.6 * u.uOpacity.value;
      if (f >= 1) {
        this.phase = "collapse";
        this.time = 0;
      }
    } else if (this.phase === "collapse") {
      const f = Math.min(1, this.time / this.collapseDur);
      u.uCollapse.value = f;
      bub.uOpacity.value = 0.6 * (1 - f);
      if (f >= 1) {
        this.onCollapse?.(this.sampledAngle);
        this.phase = "boson";
        this.time = 0;
      }
    } else if (this.phase === "boson") {
      const f = Math.min(1, this.time / this.bosonDur);
      u.uOpacity.value = Math.max(0, 1 - f * 3);
      const pulse = 0.5 + 0.5 * Math.sin(this.time * 18);
      const env = Math.sin(Math.PI * f);
      this.boson.scale.setScalar(0.25 + 0.35 * env + 0.05 * pulse);
      bos.uOpacity.value = env * 1.4;
      this.bosonLight.intensity = env * 60;
      if (f >= 1) {
        this.phase = "done";
        this.group.visible = false;
        this.bosonLight.intensity = 0;
        this.onDecay?.(this.channel);
      }
    }
  }
}
