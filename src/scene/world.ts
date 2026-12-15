// three.js 바탕: 렌더러 · 장면 · 카메라 · 후처리(블룸) · HDRI 환경 · 카메라 연출
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";

export interface Shot {
  id: string;
  name: string;
  pos: THREE.Vector3;
  target: THREE.Vector3;
  fov?: number;
}

export class World {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  composer: EffectComposer;
  bloom: UnrealBloomPass;
  texLoader = new THREE.TextureLoader();
  private flight: { from: THREE.Vector3; to: THREE.Vector3; tFrom: THREE.Vector3; tTo: THREE.Vector3; t: number; dur: number; fovFrom: number; fovTo: number } | null = null;
  follow: ((cam: THREE.PerspectiveCamera, ctl: OrbitControls, dt: number) => void) | null = null;
  maxAniso: number;
  camLight: THREE.PointLight;

  constructor(canvas: HTMLCanvasElement, quality: number) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance", logarithmicDepthBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio * quality, 3));
    this.renderer.setSize(window.innerWidth, window.innerHeight, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = false;
    this.maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.02, 2000);
    this.camera.position.set(0, 160, -170);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 600;
    this.controls.minDistance = 0.3;
    this.scene.background = new THREE.Color(0x05070b);
    this.scene.fog = new THREE.FogExp2(0x0a0d12, 0.0035);
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.7, 0.5, 0.9);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    // 카메라를 따라다니는 천장 조명 (터널은 넓어서 조명 수백 개 대신 가까운 곳만 실제 광원)
    this.camLight = new THREE.PointLight(0xfff2dd, 16, 26, 1.6);
    this.scene.add(this.camLight);
    this.scene.add(new THREE.HemisphereLight(0x9fb4d0, 0x2a2018, 0.35));
    window.addEventListener("resize", () => this.resize());
  }

  resize() {
    const w = window.innerWidth,
      h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
  }

  async loadEnv(url: string) {
    const hdr = await new HDRLoader().loadAsync(url);
    hdr.mapping = THREE.EquirectangularReflectionMapping;
    const pm = new THREE.PMREMGenerator(this.renderer);
    const env = pm.fromEquirectangular(hdr).texture;
    hdr.dispose();
    pm.dispose();
    this.scene.environment = env;
    this.scene.environmentIntensity = 0.55;
  }

  /** 사진 질감 한 벌 (색·노멀·거칠기·AO) */
  pbr(name: string, repeat: [number, number], opts: { ao?: boolean; color?: number; metal?: number; rough?: number } = {}): THREE.MeshStandardMaterial {
    const load = (suffix: string, srgb = false) => {
      const t = this.texLoader.load(`tex/${name}_${suffix}.jpg`);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(repeat[0], repeat[1]);
      t.anisotropy = this.maxAniso;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      return t;
    };
    const mat = new THREE.MeshStandardMaterial({
      map: load("diff", true),
      normalMap: load("nor"),
      roughnessMap: load("rough"),
      roughness: opts.rough ?? 1,
      metalness: opts.metal ?? 0,
      color: opts.color ?? 0xffffff,
    });
    if (opts.ao) {
      mat.aoMap = load("ao");
      mat.aoMapIntensity = 0.8;
    }
    return mat;
  }

  flyTo(pos: THREE.Vector3, target: THREE.Vector3, dur = 2.2, fov?: number) {
    this.follow = null;
    this.flight = {
      from: this.camera.position.clone(),
      to: pos.clone(),
      tFrom: this.controls.target.clone(),
      tTo: target.clone(),
      t: 0,
      dur,
      fovFrom: this.camera.fov,
      fovTo: fov ?? this.camera.fov,
    };
  }

  /** 날아가던 카메라 이동을 멈춘다 (따라가기로 바로 넘길 때) */
  cancelFlight() {
    this.flight = null;
  }

  get flying() {
    return this.flight !== null;
  }

  update(dt: number) {
    if (this.flight) {
      const f = this.flight;
      f.t += dt / f.dur;
      const u = Math.min(1, f.t);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      // 높이 쪽으로 살짝 부풀린 곡선 (터널 벽을 뚫고 지나가는 느낌을 줄임)
      const lift = Math.sin(Math.PI * e) * Math.min(25, f.from.distanceTo(f.to) * 0.15);
      this.camera.position.lerpVectors(f.from, f.to, e);
      this.camera.position.y += lift * (f.from.y > 8 || f.to.y > 8 ? 1 : 0);
      this.controls.target.lerpVectors(f.tFrom, f.tTo, e);
      this.camera.fov = f.fovFrom + (f.fovTo - f.fovFrom) * e;
      this.camera.updateProjectionMatrix();
      if (u >= 1) this.flight = null;
    } else if (this.follow) {
      this.follow(this.camera, this.controls, dt);
    }
    this.controls.update();
    // 천장 조명은 카메라 근처 터널 천장 높이에
    this.camLight.position.set(this.camera.position.x, Math.min(this.camera.position.y + 1.2, 3.4), this.camera.position.z);
    this.camLight.intensity = this.camera.position.y < 6 ? 16 : 0;
  }

  render() {
    this.composer.render();
  }
}
