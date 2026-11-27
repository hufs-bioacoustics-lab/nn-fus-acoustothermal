# NN-FUS Acoustothermal

### 집속초음파(FUS)의 음향 압력 및 온도 분포 딥러닝 예측

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hufs-bioacoustics-lab/nn-fus-acoustothermal/blob/main/colab_quickstart.ipynb)

집속초음파(focused ultrasound, FUS)가 조직 안에 만드는 **음향 압력장**과 그로 인한 **온도 상승**을 딥러닝으로 빠르게 예측하는 것을 목표로 하는 프로젝트입니다.

현재 저장소에는 딥러닝 모델의 학습 데이터(정답)를 만드는 **k-Wave 시뮬레이션 파이프라인**이 들어 있습니다. 2D 집속 트랜스듀서의 펄스파 음향장을 [k-wave-python](https://github.com/waltsims/k-wave-python)으로 계산하고, 그 결과를 열원으로 삼아 Pennes bioheat 방정식을 풀어 온도와 열 선량(CEM43)을 구합니다. 매질은 물 / 피부(연조직) / 뼈 세 층입니다.

![열원, 온도, 열 선량 분포](images/pulsed2d_5_bioheat_maps.png)

## 로드맵

- [x] **시뮬레이션 파이프라인**: 펄스파 음향(최대 압력, 강도) + bioheat(온도, CEM43), 해석해 검증 포함
- [ ] **데이터셋 생성**: 매질 구조(뼈 위치·크기, 층 두께)와 트랜스듀서·펄스 조건을 바꿔 가며 시뮬레이션을 반복하고, 입력(매질 맵, 조건)과 출력(최대 압력 맵, 온도 맵) 쌍을 저장
- [ ] **딥러닝 모델**: 매질 맵과 조건으로부터 압력·온도 분포를 예측 (예: U-Net, Fourier Neural Operator)
- [ ] **평가**: k-Wave 시뮬레이션 대비 정확도와 계산 시간 비교

## 저장소 구성

```
nn-fus-acoustothermal/
├── simulation/                                   # 학습 데이터 생성용 시뮬레이션
│   ├── at_focused_arc_2d_2layers_pulsed.py           # 펄스파 음향 (최대 양압·음압, PII, Isppa, Ispta, MI)
│   ├── at_focused_arc_2d_2layers_pulsed_bioheat.py   # 음향 + bioheat (온도, CEM43, 손상 영역)
│   └── kwave_bioheat.py                              # Pennes bioheat 솔버 (k-Wave kWaveDiffusion 포팅, 직접 실행 시 자체 검증)
├── colab_quickstart.ipynb                        # Colab에서 설치부터 실행까지
├── images/                                       # 예시 결과 그림
├── requirements.txt
└── LICENSE
```

k-wave-python에는 아직 열 솔버가 없어서, MATLAB k-Wave의 `kWaveDiffusion`과 `bioheatExact`를 Python으로 옮긴 `kwave_bioheat.py`를 함께 제공합니다.

## 실행 방법

**Colab**: 위의 *Open in Colab* 배지를 누르고 셀을 차례로 실행합니다. GPU는 필요 없습니다.

**로컬**:

```bash
git clone https://github.com/hufs-bioacoustics-lab/nn-fus-acoustothermal.git
cd nn-fus-acoustothermal
pip install -r requirements.txt

cd simulation
python kwave_bioheat.py                               # 열 솔버 검증 (수 초)
python at_focused_arc_2d_2layers_pulsed_bioheat.py    # 음향 + bioheat
```

음향 계산은 CPU 1개 기준 약 30초, 열 계산은 수 초가 걸립니다. 실행하면 결과 그림(PNG)이 `simulation/` 폴더에 저장됩니다.

## 계산 흐름

1. **음향 (µs 단위)**: 1 MHz, 20사이클 펄스 한 개를 k-space 의사스펙트럼법으로 계산합니다. 시간 간격은 CFL 조건(최대 음속 기준 0.3)과 k-Wave 안정성 조건(`check_stability`) 중 작은 값으로 자동 결정합니다.
2. **열원**: 펄스 강도 적분(PII)과 펄스 반복 주파수(PRF)로 시간 평균 강도 I_ta = PII × PRF를 구하고, Q = 2α(f₀)·I_ta로 열원을 만듭니다. 따라서 duty cycle이 자동으로 반영됩니다.
3. **열 (초 단위)**: ρC ∂T/∂t = ∇·(k∇T) − ρ_b C_b w_b (T − T_a) + Q 를 10초 가열, 20초 냉각 조건으로 계산하고 CEM43을 누적합니다. 이 방식은 k-Wave 예제 `example_diff_focused_ultrasound_heating`과 같습니다.

| 펄스 전파 | 초점 파형과 축방향 최대 압력 |
|---|---|
| ![](images/pulsed2d_2_snapshots.png) | ![](images/pulsed2d_4_focus_and_axis.png) |

## 주요 설정

| 변수 | 기본값 | 의미 |
|---|---|---|
| `pulse_cycles`, `ramp_cycles` | 20, 2 | 펄스 사이클 수, 시작·끝 cosine ramp 사이클 수 |
| `prf` | 1 kHz | 펄스 반복 주파수 (duty cycle = 펄스 길이 × PRF) |
| `ppw` | 6 | 물에서 한 파장당 격자 수 |
| `sonication_time`, `cooling_time` | 10 s, 20 s | 조사 시간, 냉각 시간 |
| `thermal_props` | 문헌 대표값 | 층별 열전도도, 비열, 혈액 관류율 |

## 검증

`simulation/kwave_bioheat.py`를 직접 실행하면 다음 두 가지를 확인합니다.

- k-Wave 예제 `example_diff_homogeneous_medium_source`와 같은 조건에서 해석해(`bioheat_exact`)와 비교합니다. 오차는 약 10⁻¹⁴ °C입니다.
- 이질 매질에서 에너지가 보존되는지 확인합니다. 상대 오차는 약 10⁻¹⁴입니다.

이와 별도로, 두 층(연조직과 뼈) 1D 문제를 독립적인 유한차분법과 비교했을 때 차이는 0.03%였습니다.

## 한계와 주의사항

- **2D 계산**: 종이 면에 수직한 방향으로 무한히 긴 구조(원통형 트랜스듀서, 원기둥 뼈)를 계산합니다. 초점 이득과 압력은 3D bowl과 직접 비교할 수 없고, 열이 덜 빠져나가므로 가열은 3D보다 크게 나옵니다.
- **열 물성치**: `thermal_props`의 값은 IT'IS 조직 데이터베이스 기준의 대표값입니다. 연구에 쓰기 전에 원 자료와 대조해 확인하십시오.
- **흡수 모델**: k-Wave는 매질 전체에 흡수 지수(`alpha_power`)를 하나만 허용합니다. 물의 값 2.0을 뼈에도 적용하므로 뼈의 흡수가 고주파에서 과장됩니다.
- **열원 근사**: Q = 2α(f₀)·I는 중심 주파수의 흡수만 반영하고, 강도는 평면파 근사(p²/ρc)로 계산합니다. 비선형 전파로 생긴 고조파의 추가 가열은 빠져 있습니다.
- **경계 조건**: 열 계산은 주기 경계를 사용합니다. 조사 시간이 길어 열이 도메인 끝까지 퍼지면 도메인을 키워야 합니다.

## k-wave-python 0.6.2에서 확인한 사항

- 통합 API `kspaceFirstOrder(..., backend="cpp")`는 시간 가변 압력 소스(`source.p`)의 스케일링이 빠져 있어 압력이 크게 잘못 계산됩니다. 0.6.3rc1에서도 같습니다. 이 저장소는 `backend="python"`을 사용합니다.
- `kWaveArray.get_distributed_source_signal`의 점 순서는 백엔드에 따라 다릅니다. `python` 백엔드는 `order="C"`, C++ 엔진(`kspaceFirstOrder2D/3D`)은 `order="F"`를 써야 합니다.

## 출처와 인용

- k-Wave: B. E. Treeby and B. T. Cox, "k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields," *J. Biomed. Opt.* 15(2), 021314 (2010).
- k-wave-python: F. Yagubbayli, D. Sinden, W. Simson, https://github.com/waltsims/k-wave-python
- `simulation/kwave_bioheat.py`의 원본: k-Wave `kWaveDiffusion.m`, `bioheatExact.m` (Copyright © Bradley Treeby and Teedah Saratoon), https://github.com/ucl-bug/k-wave

## 라이선스

[GNU LGPL v3](LICENSE). `simulation/kwave_bioheat.py`는 LGPL-3.0인 k-Wave의 파생 저작물이므로 같은 라이선스와 원저작자 표기를 유지해야 합니다.
