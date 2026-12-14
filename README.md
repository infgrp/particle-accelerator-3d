# 입자 가속기 · 양자 충돌 실험실

둘레 521 m의 고리형 충돌기를 3D로 둘러보며 두 가지를 직접 해 볼 수 있다. 하나는 입자 다발을 가속하는 일이고, 다른 하나는 검출기 안에서 충돌시키는 일이다.

- **가속**: 쌍극 자석의 자기장이 입자를 휘게 한다. RF 공동이 다발이 올 때마다 에너지를 준다.
- **복사 손실**: 전자는 싱크로트론 복사로 에너지를 잃는다. RF가 그 손실을 감당하지 못하면 입자를 잃는다.
- **충돌**: 두 파동 묶음이 겹쳐 간섭하다가 측정 순간 한 방향으로 붕괴한다. 중간 보손(Z·H·W)이 생겼다가 양자 도약으로 붕괴 갈래가 정해진다. 검출기에는 비적, 열량계 탑, 체렌코프 고리, 사라진 에너지가 남는다.

## 장치 두 가지

| | p p̄ (테바트론 방식) | e⁺ e⁻ (LEP 방식) |
|---|---|---|
| 주입 → 최고 에너지 | 150 → 980 GeV | 22 → 45.6 GeV (최대 115) |
| 실제 굽힘 반지름 · 둘레 | 754 m · 6.28 km | 3026 m · 26.7 km |
| 실제 RF 전압 | 1.2 MV | 3.63 GV |
| 볼 것 | 힉스 → γγ, ZZ*→4ℓ, W, t t̄, 제트 | Z 공명, Z → q q̄·ℓℓ·νν̄, W⁺W⁻ |

화면의 고리는 실제 장치보다 훨씬 작다. 그래서 자기장 세기는 실제 장치의 값을 쓰고, 화면 궤도 반지름에 맞게 비례로 줄여 적분한다. RF 전압도 화면에 맞게 바꾼다(시간 압축 배율 K). 복사 손실에는 같은 K를 곱한다. 그래서 RF가 감당할 수 있는 최고 에너지는 실제 장치와 같은 곳에서 막힌다. 예를 들어 LEP 방식에서 목표를 100 GeV 넘게 올리면 입자를 잃기 시작한다. 왼쪽 '실제라면' 칸에 실제 장치의 회전 주기와 시간 환산이 나온다.

## 구성

| 부분 | 기술 | 하는 일 |
|---|---|---|
| `core/` | Rust → WebAssembly | 상대론적 보리스 적분 (F = q(E + v×B), u = γβ)<br>약한 집속 자석 (장 지수 n = 0.45), RF 위상 안정성, 싱크로트론 복사와 양자 요동, 검출기 속 나선 궤적 |
| `src/sim/` | Web Worker 여러 개 | 다발을 워커마다 나눠 wasm 코어로 동시에 돌린다.<br>자기장 램프 프로그램, RF 위상 제어 루프, 다발 교차 시각 |
| `src/scene/` | three.js | 터널, 동굴, 사진 질감(PBR), HDRI 환경<br>투명 유리 빔관(굴절률 1.5, 빔 빛 산란·프레넬), 절개 쌍극 자석, 구리 RF 공동, 블룸 |
| `src/scene/sparks.ts` | GPGPU (GPUComputationRenderer) | 불꽃 입자 3만 개: 복사 광자, 벽 충돌 불꽃, 샤워, 체렌코프 빛, 솔레노이드 속 나선 |
| `src/scene/quantum.ts` | GLSL 광선 행진 | 3D 텍스처에 담은 파동함수 구름. 위상은 색, 밀도는 밝기로 그린다. 붕괴 연출 |
| `src/scene/detector.ts` | three.js | 절개한 범용 검출기(규소, 에어로젤 체렌코프, PbWO₄ 결정, 황동 하드론 열량계, 3.8 T 솔레노이드, 철 요크·뮤온 검출기)와 사건 표시 |
| `src/babylon/endView.ts` | Babylon.js (WebGPU 우선, 안 되면 WebGL2) | 다발 단면을 보여 준다. 재질은 코드로 조립한 NodeMaterial(WGSL)이다 |
| `src/ui/` | React + Tweakpane + D3 | 수치판, 조절판, 그래프 7종(가속 기록, 불변 질량, Z 공명, η–φ 지도, 파인먼 그림, QuTiP 붕괴, 빔 단면) |
| `prep/` | Python (NumPy · SciPy · QuTiP) | 미리 계산하는 자료. 아래 표 참고 |

### `prep/` 미리 계산

| 파일 | 하는 일 |
|---|---|
| `events.py` | 몬테카를로 사건 생성기. 상대론적 브라이트–비그너, 1 + cos²θ 각분포, 파편화, 바탕 사건을 쓴다 |
| `wavepacket.py` | 2D 분할 연산자 슈뢰딩거 풀이로 파동 묶음 산란을 계산한다 |
| `decay_qutip.py` | Z·H 붕괴를 린드블라드 방정식(mesolve)과 양자 도약 궤적(mcsolve)으로 풀어, 실제 붕괴 비율로 갈래를 고른다 |
| `assets.py` | Poly Haven CC0 질감과 HDRI를 받는다. MLI와 구리 노멀 맵을 만든다 |

## 원래 계획에서 바꾼 것

이 PC와 GitHub Pages(정적 호스팅)에서 그대로 쓸 수 없는 것은 다음처럼 바꿨다.

| 계획 | 바꾼 것 | 까닭 |
|---|---|---|
| Blender 모델 | 궤도를 따라 단면을 밀어내는 절차적 형상 | Blender가 없다. 궤도와 형상이 정확히 일치하는 장점도 있다 |
| PYTHIA · GEANT4 | NumPy 몬테카를로 생성기(`prep/events.py`) + Rust 검출기 궤적 | 설치·배포가 어렵다. 질량 봉우리와 각분포는 물리대로 나온다 |
| rayon 다중 스레드 | Web Worker 여러 개에 wasm 인스턴스를 하나씩 | rayon은 SharedArrayBuffer(COOP/COEP 머리글)가 필요한데 GitHub Pages는 이를 줄 수 없다 |
| Go/Node 백엔드 + WebSocket | 백엔드 없음 (모든 계산은 브라우저 + 미리 계산한 자료) | 정적 사이트로 충분하다 |
| Leva | Tweakpane | Leva는 React 컴포넌트 안에서만 쓰기 편하다. 장면 객체를 바로 묶기 쉬운 Tweakpane을 골랐다 |
| CUDA | WebGL GPGPU(불꽃)와 광선 행진(파동 구름) | 브라우저에서 GPU를 쓰는 방법 |

## 조작

- 아래 단추로 장면을 옮긴다: 전체 모습, 터널 안, 유리 빔관·RF, 절개 쌍극 자석, 초전도 가속 공동, 검출기, 충돌점 가까이, 다발 타고 달리기.
- 마우스로 끌면 돌아가고, 휠로 확대한다.
- **⚡ 충돌**을 누르면 바로 충돌 하나를 일으킨다. 최고 에너지에서는 다발이 교차할 때 저절로 충돌한다.
- 검출기 가까이에 있으면 충돌하는 동안 빔이 잠시 멈춘다. 조절판에서 끌 수 있다.
- 가속은 터보로 빨리 하거나 '목표 에너지로 바로'로 건너뛸 수 있다.

주소 뒤에 붙일 수 있는 것:

| 붙이는 것 | 뜻 |
|---|---|
| `?machine=lep` | e⁺e⁻ 장치로 시작 |
| `?shot=detector` | 그 장면에서 시작 |
| `?jump` | 최고 에너지에서 시작 |
| `?clean` | 패널을 숨긴다 |
| `?q=1.5` | 해상도 배율 |

## 실행 · 빌드

```bash
npm install
npm run dev          # 개발 서버
npm run build        # dist/ 에 정적 사이트
npm run wasm         # Rust 코어를 다시 빌드해 public/wasm/ 에 복사 (rustup target wasm32-unknown-unknown 필요)
```

미리 계산한 자료를 다시 만들 때(Python 3.12, numpy·scipy·qutip):

```bash
py -3.12 prep/events.py
py -3.12 prep/wavepacket.py
py -3.12 prep/decay_qutip.py
py -3.12 prep/assets.py
```

Rust 코어 시험은 `cargo run --release --example check`로 한다(core 폴더에서). 가속 램프 동안 살아남는 입자 수와 에너지 퍼짐을 출력한다.

`main`에 push하면 GitHub Actions가 빌드해 Pages에 올린다.

## 자료 출처

질감과 HDRI는 Poly Haven의 CC0 자료이다. 목록은 `CREDITS.md`에 있다. 붕괴 비율과 Z·H 질량·폭은 PDG 값을 썼다.
