# -*- coding: utf-8 -*-
"""
kwave_bioheat.py - Pennes bioheat 솔버 (k-Wave MATLAB의 kWaveDiffusion / bioheatExact 를 Python으로 포팅)

    ρC ∂T/∂t = ∇·(k ∇T) − ρ_b C_b w_b (T − T_a) + Q

원본 : k-Wave Toolbox (http://www.k-wave.org, https://github.com/ucl-bug/k-wave)
       kWaveDiffusion.m - Copyright (C) 2014- Bradley Treeby and Teedah Saratoon
       bioheatExact.m   - Copyright (C) 2015- Bradley Treeby and Teedah Saratoon
       k-wave-python(0.6.x)에는 아직 열 솔버가 없어서 필요한 부분만 옮김.

라이선스 : 원본과 같은 GNU Lesser General Public License v3 (또는 이후 버전).
           이 파일은 위 원본의 파생 저작물이며, 원저작자 표기를 유지해야 함.

옮긴 범위 : 주기(periodic) 경계, 1D/2D/3D, 균질·이질 매질, 혈액 관류, 열원 Q, CEM43 열 선량
            (MATLAB의 insulating/conducting 경계, 센서, 실시간 플롯, 동영상 기능은 제외)
계산 방식 : MATLAB과 동일한 k-space 의사스펙트럼법
            - 시간 적분: T ← T + dt·(확산 + 관류 + 열원), 각 항에 k-space 보정 κ = (1 − e^{−x})/x 적용
              x = dt·(D_ref·k² + P_ref). 균질 매질에서는 시간 간격과 무관하게 정확한 해를 줌
            - 이질 매질: 확산 항을 (1/ρC)·∇·(k∇T) 형태로 계산
            - CEM43: 매 스텝 dt/60 · R^(43−T) 누적 (R = 0.5 [T≥43], 0.25 [37≤T<43], 0 [T<37])

이 파일을 직접 실행하면 해석해(bioheat_exact)와 비교하는 검증을 수행함:
    python kwave_bioheat.py
"""
import numpy as np

__all__ = ["BioheatSolver", "bioheat_exact", "alpha_db_to_np"]


def alpha_db_to_np(alpha_coeff, alpha_power, freq):
    """k-Wave 흡수계수 [dB/(MHz^y cm)] → 주파수 freq [Hz]에서의 진폭 감쇠계수 [Np/m]"""
    return np.asarray(alpha_coeff) * (freq / 1e6) ** alpha_power * 100.0 / (20.0 * np.log10(np.e))


def _wavenumbers(shape, dx):
    """FFT 순서의 파수 벡터들 (k-Wave의 ifftshift(kgrid.kx_vec) 와 동일)"""
    dxs = np.broadcast_to(np.asarray(dx, dtype=float), (len(shape),))
    kvecs = []
    for d, (n, h) in enumerate(zip(shape, dxs)):
        kv = 2 * np.pi * np.fft.fftfreq(n, h)
        sh = [1] * len(shape)
        sh[d] = n
        kvecs.append(kv.reshape(sh))
    k = np.sqrt(sum(kv ** 2 for kv in kvecs))
    return kvecs, k


def _ref_value(values, ref):
    """기준값 선택: 'max' | 'min' | 'mean' | 숫자 (MATLAB의 diffusion_coeff_ref 와 동일)"""
    if isinstance(ref, str):
        return {"max": np.max, "min": np.min, "mean": np.mean}[ref](values)
    return float(ref)


class BioheatSolver:
    """Pennes bioheat 방정식 솔버 (k-Wave kWaveDiffusion 의 주기 경계 버전).

    매질 값은 스칼라(균질) 또는 격자 크기의 배열(이질)로 줄 수 있음.

    Args:
        grid_shape: 격자 크기, 예) (Nx, Ny)
        dx: 격자 간격 [m] (스칼라 또는 차원별 튜플)
        density, specific_heat, thermal_conductivity: ρ [kg/m³], C [J/(kg·K)], k [W/(m·K)]
        T0: 초기 온도 [°C]
        Q: 열원 [W/m³] (0이면 열원 없음). 실행 중 solver.Q 로 바꿀 수 있음 (가열 on/off)
        blood_density, blood_specific_heat, blood_perfusion_rate, blood_ambient_temperature:
            혈액 밀도 [kg/m³], 비열 [J/(kg·K)], 관류율 w_b [1/s], 동맥혈 온도 [°C]
            (blood_perfusion_rate 가 None 이면 관류 없음)
        diffusion_coeff_ref, perfusion_coeff_ref: k-space 보정의 기준값 ('max' 권장: 무조건 안정)
    """

    def __init__(self, grid_shape, dx, density, specific_heat, thermal_conductivity,
                 T0=37.0, Q=0.0,
                 blood_density=None, blood_specific_heat=None, blood_perfusion_rate=None,
                 blood_ambient_temperature=37.0,
                 diffusion_coeff_ref="max", perfusion_coeff_ref="max"):
        self.shape = tuple(grid_shape)
        self.ndim = len(self.shape)
        self.kvecs, self.k = _wavenumbers(self.shape, dx)

        # 확산 계수: D = p1·p2, p1 = 1/(ρC), p2 = k  (MATLAB의 diffusion_p1, diffusion_p2)
        self.p1 = 1.0 / (np.asarray(density, float) * np.asarray(specific_heat, float))
        self.p2 = np.asarray(thermal_conductivity, float)

        # 관류 계수: P = ρ_b w_b C_b / (ρC)
        if blood_perfusion_rate is not None:
            self.perfusion_coeff = (np.asarray(blood_density, float) * np.asarray(blood_perfusion_rate, float)
                                    * np.asarray(blood_specific_heat, float) * self.p1)
        else:
            self.perfusion_coeff = np.asarray(0.0)
        self.Ta = np.asarray(blood_ambient_temperature, float)

        # 균질 여부: MATLAB과 같이 모든 계수가 스칼라일 때만 균질 경로 사용
        self.homogeneous = all(np.ndim(v) == 0 for v in (self.p1, self.p2, self.perfusion_coeff, self.Ta))

        D = np.broadcast_to(self.p1 * self.p2, self.shape)
        self.D_ref = _ref_value(D, diffusion_coeff_ref)
        self.P_ref = (_ref_value(np.broadcast_to(self.perfusion_coeff, self.shape), perfusion_coeff_ref)
                      if np.any(self.perfusion_coeff != 0) else 0.0)

        self.T = np.full(self.shape, float(T0)) if np.ndim(T0) == 0 else np.array(T0, float)
        self.Q = Q
        self.cem43 = np.zeros(self.shape)
        self.time = 0.0

    # --- 푸리에 변환 (주기 경계) ---
    @staticmethod
    def _FT(x):
        return np.fft.fftn(x)

    @staticmethod
    def _IT(x):
        return np.real(np.fft.ifftn(x))

    @property
    def lesion_map(self):
        """CEM43 ≥ 240분인 영역 (MATLAB kWaveDiffusion.lesion_map 과 동일 기준)"""
        return self.cem43 >= 240

    @property
    def dt_limit(self):
        """안정한 최대 시간 간격 [s] (MATLAB kWaveDiffusion.dt_limit 포팅). 기준값이 'max'면 inf."""
        D = np.ravel(np.broadcast_to(self.p1 * self.p2, self.shape))
        k_max, k_min = self.k.max(), self.k.min()
        if not np.any(self.perfusion_coeff != 0):
            if self.D_ref >= D.max() / 2:
                return np.inf
            return -np.log(1 - 2 * self.D_ref / D.max()) / (self.D_ref * k_max ** 2)
        P = np.ravel(np.broadcast_to(self.perfusion_coeff, self.shape))
        reference = self.D_ref * k_max ** 2 + self.P_ref
        if reference >= np.max(0.5 * (D * k_max ** 2 + P)):
            return np.inf
        vals = []
        for kk in (k_max, k_min):
            r = self.D_ref * kk ** 2 + self.P_ref
            vals.append(-np.log(1 - 2 * r / np.max(D * kk ** 2 + P)) / r)
        return min(vals)

    def take_time_step(self, Nt, dt, monitor=None):
        """Nt 스텝 진행 (MATLAB kdiff.takeTimeStep(Nt, dt) 와 동일).

        Args:
            monitor: 온도를 기록할 격자 인덱스 튜플들의 리스트, 예) [(ix, iy), ...]
        Returns:
            monitor 를 주면 (Nt, 지점 수) 온도 기록, 아니면 None
        """
        if dt > self.dt_limit:
            print(f"WARNING: dt = {dt:g} s 가 안정 한계 {self.dt_limit:g} s 보다 큼")

        # k-space 보정 κ = (1 − e^{−x}) / x
        x = dt * (self.D_ref * self.k ** 2 + self.P_ref)
        with np.errstate(invalid="ignore", divide="ignore"):
            kappa = np.where(x > 0, (1 - np.exp(-x)) / x, 1.0)
        derivs = [1j * kv * np.sqrt(kappa) for kv in self.kvecs]

        # 열원 항 (Q는 이 호출 동안 일정)
        Q = np.asarray(self.Q, float)
        q_term = 0.0 if np.all(Q == 0) else self.p1 * self._IT(kappa * self._FT(np.broadcast_to(Q, self.shape)))
        use_perfusion = np.any(self.perfusion_coeff != 0)

        hist = np.empty((Nt, len(monitor))) if monitor else None
        for n in range(Nt):
            p_term = (-self.perfusion_coeff * self._IT(kappa * self._FT(self.T - self.Ta))
                      if use_perfusion else 0.0)
            if self.homogeneous:
                d_term = self.p1 * self.p2 * self._IT(-self.k ** 2 * kappa * self._FT(self.T))
            else:
                T_ft = self._FT(self.T)
                d_term = self.p1 * sum(self._IT(dv * self._FT(self.p2 * self._IT(dv * T_ft))) for dv in derivs)

            self.T = self.T + dt * (d_term + p_term + q_term)

            R = np.where(self.T >= 43, 0.5, np.where(self.T >= 37, 0.25, 0.0))
            self.cem43 = self.cem43 + dt / 60.0 * R ** (43.0 - self.T)

            if hist is not None:
                hist[n] = [self.T[idx] for idx in monitor]

        self.time += Nt * dt
        return hist


def bioheat_exact(T0, S, D, P, Ta, dx, t):
    """균질 매질 Pennes 방정식의 정확한 해 (MATLAB bioheatExact.m 포팅, 주기 경계).

    Args:
        T0: 초기 온도 배열 [°C], S: 열원 Q/(ρC) [K/s] (배열 또는 0)
        D: 열확산계수 k/(ρC) [m²/s], P: 관류 계수 [1/s], Ta: 동맥혈 온도 [°C]
        dx: 격자 간격 [m], t: 시간 [s]
    """
    T0 = np.asarray(T0, float)
    _, k = _wavenumbers(T0.shape, dx)
    a = D * k ** 2 + P
    T0_prop = np.exp(-a * t)
    with np.errstate(invalid="ignore", divide="ignore"):
        Q_prop = np.where(a > 0, (1 - T0_prop) / a, t if P == 0 else (1 - np.exp(-P * t)) / P)
    spec = T0_prop * np.fft.fftn(T0 - Ta)
    if not (np.ndim(S) == 0 and S == 0):
        spec = spec + Q_prop * np.fft.fftn(S)
    return np.real(np.fft.ifftn(spec)) + Ta


# ---------------------------------------------------------------------------
# 자체 검증: k-Wave 예제 example_diff_homogeneous_medium_source.m 과 같은 조건
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    Nx = Ny = 128
    dx = 1e-3
    rho, C, kth = 1079.0, 3540.0, 0.52
    rho_b, C_b, w_b, Ta = 1060.0, 3617.0, 0.01, 37.0
    x = (np.arange(Nx) - Nx // 2) * dx                     # k-Wave 격자 좌표 (중심 0)
    X, Y = np.meshgrid(x, x, indexing="ij")
    Q = 2e6 * np.exp(-(X / 4e-3) ** 2 - (Y / 4e-3) ** 2)   # [W/m³]
    Nt, dt = 300, 0.5

    D = kth / (rho * C)
    P = rho_b * w_b * C_b / (rho * C)
    T_exact = bioheat_exact(np.full((Nx, Ny), 37.0), Q / (rho * C), D, P, Ta, dx, Nt * dt)

    # (1) 균질 경로 (모든 계수가 스칼라)
    s1 = BioheatSolver((Nx, Ny), dx, rho, C, kth, T0=37.0, Q=Q,
                       blood_density=rho_b, blood_specific_heat=C_b, blood_perfusion_rate=w_b,
                       blood_ambient_temperature=Ta)
    s1.take_time_step(Nt, dt)

    # (2) 이질 경로 (같은 값을 배열로 넣어 이질 매질 계산식을 강제로 사용)
    ones = np.ones((Nx, Ny))
    s2 = BioheatSolver((Nx, Ny), dx, rho * ones, C * ones, kth * ones, T0=37.0, Q=Q,
                       blood_density=rho_b, blood_specific_heat=C_b, blood_perfusion_rate=w_b * ones,
                       blood_ambient_temperature=Ta)
    s2.take_time_step(Nt, dt)

    print(f"[검증 1] 해석해 최고 온도 {T_exact.max():.4f} °C")
    print(f"         균질 경로 최대 오차 {np.abs(s1.T - T_exact).max():.2e} °C")
    print(f"         이질 경로 최대 오차 {np.abs(s2.T - T_exact).max():.2e} °C")

    # (3) 이질 매질 에너지 보존: 관류 없음 → Σ ρC(T−T0)·dV = Σ Q·dV · t  이어야 함
    rho_h = np.where(X > 0, 1900.0, 1050.0)
    C_h = np.where(X > 0, 1313.0, 3600.0)
    k_h = np.where(X > 0, 0.32, 0.50)
    s3 = BioheatSolver((Nx, Ny), dx, rho_h, C_h, k_h, T0=37.0, Q=Q)
    s3.take_time_step(Nt, dt)
    E_tissue = np.sum(rho_h * C_h * (s3.T - 37.0)) * dx ** 2
    E_input = np.sum(Q) * dx ** 2 * Nt * dt
    print(f"[검증 2] 이질 매질 에너지 보존 상대 오차 {abs(E_tissue - E_input) / E_input:.2e}")
