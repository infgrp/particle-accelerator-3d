// Babylon.js 작은 창: 다발 하나를 빔 방향에서 본 단면 (가로 x · 세로 y [mm], 깊이 = 에너지 편차 δ)
// WebGPU 가 되면 WebGPUEngine + WGSL NodeMaterial, 안 되면 WebGL2. 재질은 코드로 조립한 NodeMaterial.
import {
  Engine,
  WebGPUEngine,
  Scene,
  ArcRotateCamera,
  Vector3,
  Color4,
  Color3,
  MeshBuilder,
  Matrix,
  NodeMaterial,
  InputBlock,
  TransformBlock,
  VertexOutputBlock,
  FragmentOutputBlock,
  InstancesBlock,
  NodeMaterialSystemValues,
  ViewDirectionBlock,
  FresnelBlock,
  VectorSplitterBlock,
  GradientBlock,
  GradientBlockColorStep,
  ScaleBlock,
  AddBlock,
  ShaderLanguage,
  GlowLayer,
  type AbstractEngine,
  type Mesh,
} from "@babylonjs/core";
import type { Accelerator } from "../sim/accelerator";
import { project } from "../sim/geometry";

function buildMaterial(scene: Scene, wgsl: boolean) {
  const nm = new NodeMaterial("bunchNM", scene, { emitComments: false, shaderLanguage: wgsl ? ShaderLanguage.WGSL : ShaderLanguage.GLSL });
  const position = new InputBlock("position");
  position.setAsAttribute("position");
  const normal = new InputBlock("normal");
  normal.setAsAttribute("normal");
  const inst = new InstancesBlock("instances");
  const w = ["world0", "world1", "world2", "world3"].map((n) => {
    const b = new InputBlock(n);
    b.setAsAttribute(n);
    return b;
  });
  w[0].output.connectTo(inst.world0);
  w[1].output.connectTo(inst.world1);
  w[2].output.connectTo(inst.world2);
  w[3].output.connectTo(inst.world3);
  const world = new InputBlock("world");
  world.setAsSystemValue(NodeMaterialSystemValues.World);
  world.output.connectTo(inst.world);
  const worldPos = new TransformBlock("worldPos");
  position.output.connectTo(worldPos.vector);
  inst.output.connectTo(worldPos.transform);
  const worldNrm = new TransformBlock("worldNrm");
  worldNrm.complementW = 0;
  normal.output.connectTo(worldNrm.vector);
  inst.output.connectTo(worldNrm.transform);
  const vp = new InputBlock("vp");
  vp.setAsSystemValue(NodeMaterialSystemValues.ViewProjection);
  const clip = new TransformBlock("clip");
  worldPos.output.connectTo(clip.vector);
  vp.output.connectTo(clip.transform);
  const vout = new VertexOutputBlock("vout");
  clip.output.connectTo(vout.vector);
  // 조각: 깊이(z = δ) → 색 띠 + 프레넬 테두리
  const camPos = new InputBlock("cameraPosition");
  camPos.setAsSystemValue(NodeMaterialSystemValues.CameraPosition);
  const view = new ViewDirectionBlock("view");
  worldPos.output.connectTo(view.worldPosition);
  camPos.output.connectTo(view.cameraPosition);
  const fres = new FresnelBlock("fresnel");
  worldNrm.output.connectTo(fres.worldNormal);
  view.output.connectTo(fres.viewDirection);
  const bias = new InputBlock("bias");
  bias.value = 0.05;
  const power = new InputBlock("power");
  power.value = 2.2;
  bias.output.connectTo(fres.bias);
  power.output.connectTo(fres.power);
  const split = new VectorSplitterBlock("split");
  worldPos.output.connectTo(split.xyzw);
  // z ∈ [−1, 1] → [0, 1]
  const half = new InputBlock("half");
  half.value = 0.5;
  const sc = new ScaleBlock("zs");
  split.z.connectTo(sc.input);
  half.output.connectTo(sc.factor);
  const add = new AddBlock("zoff");
  sc.output.connectTo(add.left);
  half.output.connectTo(add.right);
  const grad = new GradientBlock("grad");
  grad.colorSteps = [
    new GradientBlockColorStep(0, new Color3(1.0, 0.25, 0.12)),
    new GradientBlockColorStep(0.5, new Color3(1.0, 0.62, 0.25)),
    new GradientBlockColorStep(1, new Color3(1.0, 0.97, 0.88)),
  ];
  add.output.connectTo(grad.gradient);
  const white = new InputBlock("rim");
  white.value = new Color3(0.55, 0.8, 1.0);
  const rim = new ScaleBlock("rimS");
  white.output.connectTo(rim.input);
  fres.fresnel.connectTo(rim.factor);
  const col = new AddBlock("col");
  grad.output.connectTo(col.left);
  rim.output.connectTo(col.right);
  const fout = new FragmentOutputBlock("fout");
  col.output.connectTo(fout.rgb);
  nm.addOutputNode(vout);
  nm.addOutputNode(fout);
  nm.build(false);
  return nm;
}

export class EndView {
  engine!: AbstractEngine;
  scene!: Scene;
  mesh!: Mesh;
  api = "WebGL2";
  private mats = new Float32Array(0);
  private n = 0;
  private timer = 0;

  async init(canvas: HTMLCanvasElement) {
    let wgsl = false;
    try {
      if (await WebGPUEngine.IsSupportedAsync) {
        const e = new WebGPUEngine(canvas, { antialias: true, adaptToDeviceRatio: true });
        await e.initAsync();
        this.engine = e;
        this.api = "WebGPU";
        wgsl = true;
      }
    } catch (err) {
      console.warn("WebGPU 실패 → WebGL2", err);
    }
    if (!this.engine) this.engine = new Engine(canvas, true, { preserveDrawingBuffer: false, stencil: false }, true);
    const scene = new Scene(this.engine);
    this.scene = scene;
    scene.clearColor = new Color4(0.02, 0.03, 0.05, 0);
    const cam = new ArcRotateCamera("c", -Math.PI / 2, Math.PI / 2, 5, Vector3.Zero(), scene);
    cam.attachControl(canvas, true);
    cam.lowerRadiusLimit = 3;
    cam.upperRadiusLimit = 45;
    cam.wheelPrecision = 40;
    // 축과 빔관 벽 (반지름 = 구멍 크기)
    const ring = MeshBuilder.CreateTorus("pipe", { diameter: 24, thickness: 0.08, tessellation: 128 }, scene);
    ring.rotation.x = Math.PI / 2;
    const ax1 = MeshBuilder.CreateLines("ax", { points: [new Vector3(-13, 0, 0), new Vector3(13, 0, 0)] }, scene);
    const ax2 = MeshBuilder.CreateLines("ay", { points: [new Vector3(0, -13, 0), new Vector3(0, 13, 0)] }, scene);
    ax1.color = ax2.color = new Color3(0.35, 0.45, 0.6);
    let mat: NodeMaterial;
    try {
      mat = buildMaterial(scene, wgsl);
    } catch (e) {
      console.warn("NodeMaterial(WGSL) 실패 → GLSL", e);
      mat = buildMaterial(scene, false);
    }
    this.mesh = MeshBuilder.CreateSphere("p", { diameter: 0.07, segments: 6 }, scene);
    this.mesh.material = mat;
    const glow = new GlowLayer("glow", scene, { blurKernelSize: 24 });
    glow.intensity = 0.6;
    this.engine.runRenderLoop(() => scene.render());
    window.addEventListener("resize", () => this.engine.resize());
  }

  /** 다발 b 의 입자를 단면 좌표로 */
  update(acc: Accelerator, b = 0, dt = 0.016) {
    if (!this.mesh) return;
    this.timer += dt;
    if (this.timer < 0.08) return;
    this.timer = 0;
    const per = acc.params.perBunch;
    const a = acc.positions;
    if (this.mats.length < per * 16) this.mats = new Float32Array(per * 16);
    // 다발 무게 중심의 s 에서 바깥 거리 xo 를 잰다
    let n = 0;
    const scale = 40; // 1 m → 40 단위 (구멍 0.3 m = 12 단위, 1 단위 = 2.5 mm)
    const m = Matrix.Identity();
    for (let i = b * per; i < (b + 1) * per; i++) {
      const d = a[i * 4 + 3];
      if (d <= -5) continue;
      const pr = project(a[i * 4], a[i * 4 + 2]);
      const x = pr.xo * scale,
        y = a[i * 4 + 1] * scale,
        z = Math.max(-1, Math.min(1, d * 1500));
      Matrix.TranslationToRef(x, y, z, m);
      m.copyToArray(this.mats, n * 16);
      n++;
    }
    this.n = n;
    this.mesh.thinInstanceSetBuffer("matrix", this.mats.subarray(0, Math.max(1, n) * 16), 16, false);
    this.mesh.thinInstanceCount = n;
  }

  get count() {
    return this.n;
  }
}
