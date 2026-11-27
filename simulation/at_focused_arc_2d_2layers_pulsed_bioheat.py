# -*- coding: utf-8 -*-
"""at_focused_arc_2D_2layers_pulsed_bioheat

## 2D 집속 트랜스듀서 + 물/피부/뼈 매질 - Pulsed Wave + Bioheat(온도 상승) 예제

at_focused_bowl_3d_2layers_H.py (3D, 연속파 CW)를 2D 펄스파(pulsed wave)로 바꾼 예제.

3D CW 버전과 달라진 점
  1. 차원   : 3D bowl → 2D arc (같은 곡률 반지름·직경)
              2D는 종이 면에 수직한 방향으로 무한히 긴 구조를 계산하는 것과 같음
              (arc = 원통형 곡면 트랜스듀서, 뼈 = 무한히 긴 원기둥)
              → 초점 이득과 압력 크기가 3D bowl보다 작음
  2. Source : create_cw_signals(연속 사인파) → 펄스 신호 (사이클 수, ramp, PRF 지정)
  3. Sensor : 마지막 1주기만 기록 → 처음부터 끝까지 전 시간 기록
  4. 후처리 : FFT 진폭 추출 → 시간 영역 지표 (PPP, PNP, PII, Isppa, Ispta, MI)
  5. 시간 간격 : CFL 조건(최대 음속 기준)과 k-Wave 안정성 조건(check_stability) 중 작은 값
              (3D CW 버전 설정은 뼈에서 CFL 1.17 + 강한 흡수 때문에 발산(NaN)함)
  6. 실행   : 통합 API kspaceFirstOrder(backend="python") - GPU·C++ 바이너리 없이 CPU에서 실행
  7. Bioheat: 음향 결과로 열원 Q를 만들고 Pennes bioheat 방정식으로 온도·열 선량(CEM43) 계산
              (k-wave-python에는 열 솔버가 없어 k-Wave MATLAB의 kWaveDiffusion 을 포팅한
               kwave_bioheat.py 사용)

Colab에서 실행:  !pip install k-wave-python
                 kwave_bioheat.py 를 이 스크립트와 같은 폴더에 업로드
"""

import matplotlib.pyplot as plt
import numpy as np

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.checks import check_stability
from kwave.utils.kwave_array import kWaveArray
from kwave.utils.math import round_even

from kwave_bioheat import BioheatSolver, alpha_db_to_np   # 같은 폴더의 kwave_bioheat.py

DEVICE = "cpu"    # "cpu" (NumPy) 또는 "gpu" (CuPy 설치 필요)

"""## 파라미터"""

# --- 매질 물성치 (3D CW 버전과 동일) ---
# 1. 배경 매질 (Layer 1: 물)
c0_val, rho0_val, BonA0_val, alpha0_val = 1500.0, 1000.0, 5.0, 0.0022
alpha_pow_val = 2.0          # 모든 층에 공통인 흡수 지수 y (k-Wave는 하나의 값만 허용)
# 2. 하단 매질 (Layer 2: 피부/연조직)
c1_val, rho1_val, BonA1_val, alpha1_val = 1650.0, 1100.0, 8.0, 0.5
# 3. 삽입 매질 (Layer 3: 뼈) - alpha_power=2 이므로 고주파에서 흡수가 매우 커짐
c2_val, rho2_val, BonA2_val, alpha2_val = 3500.0, 1900.0, 10.0, 10.0

# --- 층 위치 (bowl/arc 꼭짓점 기준 깊이, 3D CW 버전과 같은 물리적 위치) ---
#     격자 개수가 아니라 mm로 지정하므로 ppw를 바꿔도 구조가 그대로 유지됨
skin_depth: float    = 20e-3   # 피부층 시작 깊이 [m]
bone_depth: float    = 35e-3   # 뼈(원) 중심 깊이 [m]
bone_radius: float   = 6.5e-3  # 뼈 반지름 [m]

# --- 소스 ---
source_f0            = 1.0e6   # 중심 주파수 [Hz]
source_roc           = 30e-3   # 곡률 반지름 [m]  (기하학적 초점 = 꼭짓점에서 30 mm)
source_diameter      = 30e-3   # 직경(aperture) [m]
source_amp           = 1.0e6   # 소스 표면 압력 진폭 [Pa]
source_phase         = 0.0     # 위상 [rad]

# --- ★ 펄스 파라미터 ---
pulse_cycles: int    = 20      # 펄스 한 개의 사이클 수 → PD = 20 µs @ 1 MHz
ramp_cycles: float   = 2       # 시작·끝 cosine ramp 사이클 수 (0이면 사각 펄스)
                               # 급격한 on/off는 격자가 표현 못 하는 고주파를 만들므로 1~2 권장
prf: float           = 1.0e3   # 펄스 반복 주파수 [Hz] → duty cycle = PD × PRF = 2 %
n_pulses: int        = 1       # 실제로 계산할 펄스 개수
                               # 펄스 간격(1 ms)이 음장 소멸 시간(~50 µs)보다 훨씬 길어 펄스끼리
                               # 간섭이 없으므로 1개만 계산하고 PRF는 후처리(Ispta)에만 사용.
                               # 2개 이상이면 시뮬레이션 시간이 (n_pulses-1)/PRF 만큼 늘어남

# --- 격자 ---
axial_size: float    = 50.0e-3  # 축방향 깊이 [m]
lateral_size: float  = 40.0e-3  # 측방향 너비 [m]
ppw: int             = 6        # 물에서 한 파장당 격자 수 (f0 기준)
                                # 3D 버전은 계산량 때문에 3을 썼지만, 2D는 가벼우므로 6 사용.
                                # 펄스의 넓은 대역과 비선형 고조파(2f0, 3f0)를 표현하려면 클수록 좋음
cfl: float           = 0.3      # CFL number (최대 음속 기준, k-Wave 권장값)
source_x_offset: int = 20       # 소스를 격자 경계에서 안쪽으로 띄우는 격자 수
bli_tolerance: float = 0.01
upsampling_rate: int = 10

"""## Grid"""

dx: float = c0_val / (ppw * source_f0)
Nx: int = round_even(axial_size / dx) + source_x_offset
Ny: int = round_even(lateral_size / dx)
kgrid = kWaveGrid(Vector([Nx, Ny]), Vector([dx, dx]))

"""## Medium"""

sound_speed_map = c0_val * np.ones((Nx, Ny))
density_map     = rho0_val * np.ones((Nx, Ny))
BonA_map        = BonA0_val * np.ones((Nx, Ny))
alpha_coeff_map = alpha0_val * np.ones((Nx, Ny))

# 피부층: 꼭짓점에서 skin_depth 이후 전부
skin_start_idx = source_x_offset + int(round(skin_depth / dx))
sound_speed_map[skin_start_idx:, :] = c1_val
density_map[skin_start_idx:, :]     = rho1_val
BonA_map[skin_start_idx:, :]        = BonA1_val
alpha_coeff_map[skin_start_idx:, :] = alpha1_val

# 뼈: 중앙 축 위, 깊이 bone_depth 에 반지름 bone_radius 인 원
ix_g, iy_g = np.ogrid[:Nx, :Ny]
bone_cx = source_x_offset + bone_depth / dx
bone_cy = Ny // 2
bone_mask = (ix_g - bone_cx) ** 2 + (iy_g - bone_cy) ** 2 <= (bone_radius / dx) ** 2
sound_speed_map[bone_mask] = c2_val
density_map[bone_mask]     = rho2_val
BonA_map[bone_mask]        = BonA2_val
alpha_coeff_map[bone_mask] = alpha2_val

medium = kWaveMedium(sound_speed=sound_speed_map,
                     density=density_map,
                     BonA=BonA_map,
                     alpha_coeff=alpha_coeff_map,
                     alpha_power=alpha_pow_val)

"""## Time - ★ 안정한 시간 간격 자동 결정"""

# (a) CFL 조건: 가장 빠른 매질(뼈)에서도 CFL ≤ cfl
dt_cfl = cfl * dx / sound_speed_map.max()
# (b) 흡수 매질의 안정성 조건 (k-Wave 제공 함수, 뼈의 강한 흡수가 여기서 걸림)
dt_stab = check_stability(kgrid, medium)
# 두 조건 중 작은 값에 10 % 여유, 한 주기당 정수 개의 샘플이 되도록 올림
ppp: int = int(np.ceil(1.0 / (source_f0 * min(dt_cfl, 0.9 * dt_stab))))
dt: float = 1.0 / (ppp * source_f0)

# 종료 시간 = (펄스 개수-1)×펄스 간격 + 펄스 길이 + 파동이 도메인 대각선을 가로지르는 시간
pulse_duration = pulse_cycles / source_f0
t_end = (n_pulses - 1) / prf + pulse_duration + np.hypot(Nx * dx, Ny * dx) / c0_val
Nt: int = int(np.round(t_end / dt))
kgrid.setTime(Nt, dt)

print(f"grid: {Nx} x {Ny},  dx = {dx * 1e3:.3f} mm,  dt = {dt * 1e9:.2f} ns "
      f"(CFL 한계 {dt_cfl * 1e9:.1f} ns, 안정성 한계 {dt_stab * 1e9:.1f} ns)")
print(f"Nt = {Nt},  t_end = {t_end * 1e6:.1f} µs,  CFL(뼈) = {c2_val * dt / dx:.2f}")

# 매질 확인
y_all_mm = 1e3 * (np.arange(Ny) - Ny // 2) * dx
x_all_mm = 1e3 * (np.arange(Nx) - source_x_offset) * dx      # 꼭짓점 기준 깊이
plt.figure(figsize=(5, 6))
plt.imshow(sound_speed_map, extent=[y_all_mm[0], y_all_mm[-1], x_all_mm[-1], x_all_mm[0]])
plt.colorbar(label='Sound speed [m/s]')
plt.title('Medium map')
plt.xlabel('Lateral [mm]')
plt.ylabel('Axial depth [mm]')
plt.tight_layout()
plt.savefig('pulsed2d_0_medium.png', dpi=110)

"""## Source - 펄스 신호 + 2D arc 트랜스듀서"""


def make_pulsed_signal(t, f0, amp, phase, pulse_cycles, ramp_cycles, prf, n_pulses):
    """펄스(톤버스트) 신호 생성.

    각 펄스는 pulse_cycles 사이클의 사인파이고, 시작과 끝에 ramp_cycles 길이의
    cosine ramp(부드러운 on/off)를 적용함. 펄스는 1/prf 간격으로 n_pulses 개 반복됨.

    Returns:
        shape (1, Nt) 신호 (kWaveArray의 요소 1개에 해당)
    """
    pd = pulse_cycles / f0
    t_ramp = ramp_cycles / f0
    sig = np.zeros_like(t)

    for k in range(n_pulses):
        tau = t - k / prf                   # k번째 펄스 시작 시점을 0으로 하는 시간
        on = (tau >= 0) & (tau <= pd)       # 펄스가 켜져 있는 구간
        tk = tau[on]

        env = np.ones_like(tk)              # 포락선(envelope)
        if t_ramp > 0:
            up = tk < t_ramp                # 상승 구간
            env[up] = 0.5 * (1 - np.cos(np.pi * tk[up] / t_ramp))
            down = tk > pd - t_ramp         # 하강 구간
            env[down] = 0.5 * (1 - np.cos(np.pi * (pd - tk[down]) / t_ramp))

        sig[on] += amp * env * np.sin(2 * np.pi * f0 * tk + phase)

    return sig[np.newaxis, :]


t_axis = np.squeeze(kgrid.t_array)
source_sig = make_pulsed_signal(t_axis, source_f0, source_amp, source_phase,
                                pulse_cycles, ramp_cycles, prf, n_pulses)

# arc 위치(꼭짓점)와 초점 방향: 3D bowl과 같은 방식
arc_pos = [kgrid.x_vec[0].item() + source_x_offset * dx, 0.0]
focus_pos = [kgrid.x_vec[-1].item(), 0.0]

karray = kWaveArray(bli_tolerance=bli_tolerance, upsampling_rate=upsampling_rate)
karray.add_arc_element(arc_pos, source_roc, source_diameter, focus_pos)

source = kSource()
source.p_mask = karray.get_array_binary_mask(kgrid)
# python 백엔드는 마스크 점을 C(행 우선) 순서로 읽으므로 order="C"
# (C++ 엔진인 kspaceFirstOrder2D/3D 를 쓸 때는 order="F")
source.p = karray.get_distributed_source_signal(kgrid, source_sig, order="C")

fig, ax = plt.subplots(1, 1, figsize=(9, 3))
ax.plot(t_axis * 1e6, source_sig[0] / 1e6, 'b-', lw=0.8)
ax.set(xlabel='Time [µs]', ylabel='Pressure [MPa]',
       title=f'Source signal: {pulse_cycles} cycles @ {source_f0 / 1e6:g} MHz '
             f'(PD = {pulse_duration * 1e6:.0f} µs, PRF = {prf / 1e3:g} kHz, '
             f'duty = {pulse_duration * prf * 100:.1f} %)')
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('pulsed2d_1_source_signal.png', dpi=110)

"""## Sensor - ★ 전 시간 기록"""

sensor = kSensor()
sensor.mask = np.zeros((Nx, Ny), dtype=bool)
sensor.mask[(source_x_offset + 1):-1, :] = True    # 소스 바로 앞부터 끝까지 전체 영역
sensor.record = ['p']                              # 처음부터 끝까지의 압력 시계열

"""## Simulation"""

sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor,
                               backend="python",
                               device=DEVICE,
                               pml_size="auto",     # PML 두께 자동 선택
                               pml_inside=False,    # PML을 격자 바깥에 추가
                               dtype=np.float32,    # 메모리 절약 (C++ 엔진과 같은 단정밀도)
                               quiet=False)

"""## Post-processing - ★ 펄스 지표 계산"""

# 1) (축방향, 측방향, 시간) 배열로 변환. python 백엔드 출력: (센서 수, Nt), C 순서
p = sensor_data['p']
p = p.get() if hasattr(p, 'get') else np.asarray(p)   # GPU(CuPy) 배열이면 CPU로 가져옴
n_ax = Nx - (source_x_offset + 2)
p_plane = p.reshape(n_ax, Ny, -1)
del p, sensor_data

if not np.isfinite(p_plane).all():
    raise RuntimeError("시뮬레이션이 발산함(NaN/Inf). cfl을 낮추거나 매질 흡수 설정을 확인할 것")

# 2) 위치별 최대 양압 / 최대 음압
p_max = p_plane.max(axis=2)          # peak positive pressure [Pa]
p_min = p_plane.min(axis=2)          # peak negative pressure (음수) [Pa]

# 3) 펄스 강도 적분 PII = ∫ p² / (ρc) dt  [J/m²]  (평면파 근사, 위치별 ρ, c 사용)
rho_plane = density_map[(source_x_offset + 1):-1, :]
c_plane = sound_speed_map[(source_x_offset + 1):-1, :]
PII = np.einsum('ijk,ijk->ij', p_plane, p_plane, dtype=np.float64) * dt / (rho_plane * c_plane)

# 4) 공간 최대점(spatial peak)
ix, iy = np.unravel_index(np.argmax(p_max), p_max.shape)

x_mm = x_all_mm[(source_x_offset + 1):-1]    # 꼭짓점 기준 깊이 [mm]
y_mm = y_all_mm

# 5) 펄스 지표
PPP = p_max[ix, iy]
PNP = -p_min[ix, iy]
Isppa = PII[ix, iy] / pulse_duration          # [W/m²]
Ispta = PII[ix, iy] * prf                     # [W/m²]
MI = (np.max(-p_min) / 1e6) / np.sqrt(source_f0 / 1e6)

print("\n===== Pulsed-wave 결과 (2D) =====")
print(f"spatial peak 위치 : 깊이 {x_mm[ix]:.2f} mm, 측방향 {y_mm[iy]:.2f} mm "
      f"(기하학적 초점 {source_roc * 1e3:.0f} mm), 음속 {c_plane[ix, iy]:.0f} m/s 영역")
print(f"PPP   = {PPP / 1e6:.2f} MPa,  PNP = {PNP / 1e6:.2f} MPa (spatial peak 위치)")
print(f"Isppa = {Isppa / 1e4:.1f} W/cm²,  Ispta = {Ispta / 1e4:.2f} W/cm² "
      f"(duty cycle {pulse_duration * prf * 100:.1f} %)")
print(f"MI    = {MI:.2f}  (최대 음압 지점 기준, 감쇠 보정 없음)")

"""## Visualisation"""

ext = [y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]]   # 가로: 측방향, 세로: 깊이 (위가 소스)


def draw_layers(ax):
    """피부층/뼈 경계를 흰 선으로 표시"""
    ax.contour(y_mm, x_mm, c_plane, levels=[0.5 * (c0_val + c1_val), 0.5 * (c1_val + c2_val)],
               colors='w', linewidths=0.7)


# (1) 펄스 전파 스냅샷: 펄스의 앞/뒤가 주요 지점을 지나는 시각 (물 음속 기준 근사)
#     펄스 길이(pulse_cycles)를 바꿔도 의미 있는 장면이 나오도록 사건 기준으로 시각을 정함
t_us = np.arange(p_plane.shape[2]) * dt * 1e6
snaps = [(skin_depth / c0_val,                                   'Pulse front at skin'),
         (pulse_duration / 2 + source_roc / c0_val,              'Pulse centre at focus'),
         (pulse_duration + source_roc / c0_val,                  'Pulse tail at focus'),
         (pulse_duration + (bone_depth + bone_radius) / c0_val,  'Pulse tail past bone')]
vlim = 0.5 * np.abs(p_plane).max() / 1e6
fig1, axes1 = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
for a, (t_s, label) in zip(axes1, snaps):
    k = min(int(round(t_s / dt)), p_plane.shape[2] - 1)
    im = a.imshow(p_plane[:, :, k] / 1e6, extent=ext, cmap='RdBu_r', vmin=-vlim, vmax=vlim)
    draw_layers(a)
    a.set(title=f'{label}\nt = {t_us[k]:.1f} µs', xlabel='Lateral [mm]')
axes1[0].set_ylabel('Axial depth [mm]')
fig1.colorbar(im, ax=axes1, shrink=0.8).ax.set_title('[MPa]', fontsize='small')
fig1.suptitle('Pulse propagation')
fig1.savefig('pulsed2d_2_snapshots.png', dpi=110)

# (2) 최대 양압 / 최대 음압 분포
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(11, 6))
im2a = ax2a.imshow(p_max / 1e6, extent=ext, cmap='hot')
draw_layers(ax2a)
ax2a.plot(y_mm[iy], x_mm[ix], 'c+', ms=12, mew=2)
ax2a.set(title='Peak positive pressure', xlabel='Lateral [mm]', ylabel='Axial depth [mm]')
fig2.colorbar(im2a, ax=ax2a).ax.set_title('[MPa]', fontsize='small')
im2b = ax2b.imshow(-p_min / 1e6, extent=ext, cmap='hot')
draw_layers(ax2b)
ax2b.set(title='Peak negative pressure (|p_min|)', xlabel='Lateral [mm]')
fig2.colorbar(im2b, ax=ax2b).ax.set_title('[MPa]', fontsize='small')
fig2.tight_layout()
fig2.savefig('pulsed2d_3_peak_pressure.png', dpi=110)

# (3) spatial peak 위치의 시간 파형 + 축방향 최대 압력 분포
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(13, 4))
ax3a.plot(t_us, p_plane[ix, iy, :] / 1e6, 'b-', lw=0.8)
ax3a.set(xlabel='Time [µs]', ylabel='Pressure [MPa]',
         title=f'Waveform at spatial peak ({x_mm[ix]:.1f} mm depth)')
ax3a.grid(alpha=0.3)
ax3b.plot(x_mm, p_max[:, Ny // 2] / 1e6, 'r-', label='Peak positive')
ax3b.plot(x_mm, -p_min[:, Ny // 2] / 1e6, 'b-', label='Peak negative (|p_min|)')
ax3b.axvline(source_roc * 1e3, color='k', ls='--', lw=0.8, label='Geometric focus')
ax3b.axvline(skin_depth * 1e3, color='g', ls=':', lw=1, label='Skin surface')
ax3b.axvspan((bone_depth - bone_radius) * 1e3, (bone_depth + bone_radius) * 1e3,
             color='gray', alpha=0.2, label='Bone')
ax3b.set(xlabel='Axial position [mm]', ylabel='Pressure [MPa]', title='On-axis peak pressure')
ax3b.legend(fontsize='small')
ax3b.grid(alpha=0.3)
fig3.tight_layout()
fig3.savefig('pulsed2d_4_focus_and_axis.png', dpi=110)


"""## Bioheat - ★ 온도 상승과 열 선량 (Pennes bioheat 방정식)

음향(µs)과 열(초)은 시간 규모가 크게 달라 따로 계산함 (k-Wave 예제 example_diff_focused_ultrasound_heating 과 같은 방식):
  1) 펄스 한 개의 음향 결과 → 시간 평균 열원  Q = 2·α(f0)·I_ta,  I_ta = PII × PRF  (duty cycle 자동 반영)
  2) Q 를 넣어 Pennes bioheat 방정식을 초 단위로 계산
       ρC ∂T/∂t = ∇·(k∇T) − ρ_b C_b w_b (T − T_a) + Q
"""

# --- 열 물성치: 문헌 대표값 (IT'IS Foundation tissue database 기준, 연구 목적에 맞게 확인·수정할 것) ---
#     k: 열전도도 [W/(m·K)],  C: 비열 [J/(kg·K)],  w: 혈액 관류율 [1/s]
#     (밀도는 음향 시뮬레이션의 density_map 을 그대로 사용)
thermal_props = {
    0: dict(k=0.60, C=4178.0, w=0.0),       # 물 (관류 없음)
    1: dict(k=0.37, C=3391.0, w=1.96e-3),   # 피부/연조직 (IT'IS 피부, 관류 106 mL/min/kg)
    2: dict(k=0.32, C=1313.0, w=3.2e-4),    # 뼈 (IT'IS 피질골, 관류 10 mL/min/kg)
}
rho_blood, C_blood, T_blood = 1050.0, 3617.0, 37.0   # 혈액 밀도, 비열, 동맥혈 온도
T_init = 37.0                                        # 초기 온도 [°C]

# --- 조사 프로토콜 (k-Wave 예제와 동일: 10초 가열 → 20초 냉각) ---
sonication_time = 10.0   # 펄스열 조사 시간 [s]
cooling_time    = 20.0   # 조사 후 냉각 시간 [s]
dt_thermal      = 0.1    # 열 계산 시간 간격 [s]

# 1) 층 번호 맵 (0: 물, 1: 피부/연조직, 2: 뼈) → 음향 센서 영역과 같은 크기로 잘라냄
tissue_id = np.zeros((Nx, Ny), dtype=int)
tissue_id[skin_start_idx:, :] = 1
tissue_id[bone_mask] = 2
tid = tissue_id[(source_x_offset + 1):-1, :]
k_map = np.choose(tid, [thermal_props[i]['k'] for i in range(3)])
C_map = np.choose(tid, [thermal_props[i]['C'] for i in range(3)])
w_map = np.choose(tid, [thermal_props[i]['w'] for i in range(3)])

# 2) 열원 Q [W/m³]
alpha_plane = alpha_db_to_np(alpha_coeff_map[(source_x_offset + 1):-1, :], alpha_pow_val, source_f0)  # [Np/m]
I_ta = PII * prf                    # 시간 평균 강도 [W/m²]
Q = 2 * alpha_plane * I_ta          # [W/m³]

# 3) Pennes bioheat 계산 (주기 경계: 열이 도메인 끝까지 퍼지지 않는 조사 시간에서만 유효)
thermal = BioheatSolver(Q.shape, dx,
                        density=rho_plane, specific_heat=C_map, thermal_conductivity=k_map,
                        T0=T_init, Q=Q,
                        blood_density=rho_blood, blood_specific_heat=C_blood,
                        blood_perfusion_rate=w_map, blood_ambient_temperature=T_blood)

iq = np.unravel_index(np.argmax(Q), Q.shape)       # 열원 최대 지점
monitor = [iq, (ix, iy)]                           # [열원 최대 지점, 음압 최대 지점]의 온도 기록

T_hist_on = thermal.take_time_step(int(round(sonication_time / dt_thermal)), dt_thermal, monitor=monitor)
T_heat = thermal.T.copy()                          # 가열 직후 온도
thermal.Q = 0                                      # 조사 종료
T_hist_off = thermal.take_time_step(int(round(cooling_time / dt_thermal)), dt_thermal, monitor=monitor)
T_cool = thermal.T.copy()                          # 냉각 후 온도

T_hist = np.vstack([np.full((1, len(monitor)), T_init), T_hist_on, T_hist_off])
t_th = np.arange(T_hist.shape[0]) * dt_thermal

jt = np.unravel_index(np.argmax(T_heat), T_heat.shape)
lesion_area = thermal.lesion_map.sum() * dx ** 2 * 1e6      # [mm²] (2D 단면적)
print("\n===== Bioheat 결과 (2D) =====")
print(f"열원 최대 Q = {Q.max() / 1e6:.1f} W/cm³ (깊이 {x_mm[iq[0]]:.2f} mm, 측방향 {y_mm[iq[1]]:.2f} mm, "
      f"음속 {c_plane[iq]:.0f} m/s 영역)")
print(f"조사 {sonication_time:g} s 직후 최고 온도 {T_heat.max():.1f} °C (상승 {T_heat.max() - T_init:.1f} °C, "
      f"깊이 {x_mm[jt[0]]:.2f} mm)")
print(f"냉각 {cooling_time:g} s 후 최고 온도 {T_cool.max():.1f} °C")
print(f"최대 열 선량 CEM43 = {thermal.cem43.max():.3g} 분,  손상 영역(CEM43 ≥ 240분) 면적 = {lesion_area:.2f} mm²")

# (4) 열원 / 온도 / 열 선량 분포 (초점 주변 확대)
zoom_lat, zoom_ax = (-10, 10), (15, 45)            # 확대 범위 [mm]
log_cem = np.log10(np.maximum(thermal.cem43, 1e-3))
panels = [(Q / 1e6, 'Heat deposition Q', '[W/cm³]', 'inferno', None, None),
          (T_heat, f'Temperature after {sonication_time:g} s heating', '[°C]', 'hot', T_init, None),
          (T_cool, f'Temperature after {cooling_time:g} s cooling', '[°C]', 'hot', T_init, None),
          (log_cem, 'Thermal dose log10(CEM43)', '[log10 min]', 'viridis', -3, None)]
fig5, axes5 = plt.subplots(1, 4, figsize=(17, 5))
for a, (img, title, unit, cmap, vmin, vmax) in zip(axes5, panels):
    im = a.imshow(img, extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
    draw_layers(a)
    a.set(title=title, xlabel='Lateral [mm]', xlim=zoom_lat, ylim=zoom_ax[::-1])
    fig5.colorbar(im, ax=a, shrink=0.8).ax.set_title(unit, fontsize='small')
if thermal.lesion_map.any():
    axes5[3].contour(y_mm, x_mm, thermal.lesion_map.astype(float), levels=[0.5], colors='r', linewidths=1.2)
    axes5[3].text(0.03, 0.03, 'red: lesion (CEM43 ≥ 240 min)', transform=axes5[3].transAxes,
                  color='r', fontsize='small')
axes5[0].set_ylabel('Axial depth [mm]')
fig5.tight_layout()
fig5.savefig('pulsed2d_5_bioheat_maps.png', dpi=110)

# (5) 온도-시간 곡선
fig6, ax6 = plt.subplots(1, 1, figsize=(8, 4))
ax6.axvspan(0, sonication_time, color='orange', alpha=0.15, label='Sonication (pulsed)')
ax6.plot(t_th, T_hist[:, 0], 'r-', label=f'Max heat source ({x_mm[iq[0]]:.1f} mm, c = {c_plane[iq]:.0f} m/s)')
ax6.plot(t_th, T_hist[:, 1], 'b-', label=f'Max pressure ({x_mm[ix]:.1f} mm, c = {c_plane[ix, iy]:.0f} m/s)')
ax6.axhline(43, color='k', ls=':', lw=0.8)
ax6.set(xlabel='Time [s]', ylabel='Temperature [°C]', title='Temperature history')
ax6.legend(fontsize='small')
ax6.grid(alpha=0.3)
fig6.tight_layout()
fig6.savefig('pulsed2d_6_temperature_history.png', dpi=110)

plt.show()
