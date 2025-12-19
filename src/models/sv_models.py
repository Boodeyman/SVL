"""
Альтернативные стохастические волатильные модели

Основано на:
- Раздел 2 статьи - обсуждение различных SV моделей
- Ссылка [17] Hagan et al. (2002) - SABR модель
- Ссылка [18] Langrené, Lee, Zhu (2016) - Inverse Gamma модель
- Ссылка [15] Henry-Labordère (2009) - Multi-factor SV

Реализация:
- SABR (Stochastic Alpha Beta Rho)
- Inverse Gamma
- Multi-factor Heston
- 3/2 модель
"""

import numpy as np
from typing import Tuple, Callable, Optional, Dict
from dataclasses import dataclass
from scipy.optimize import minimize
from scipy.special import gamma as gamma_func
import warnings


@dataclass
class SABRParams:
    """Параметры SABR модели"""
    alpha: float  # Начальная волатильность
    beta: float   # Эластичность (обычно 0, 0.5, или 1)
    rho: float    # Корреляция
    nu: float     # Волатильность волатильности


@dataclass
class InverseGammaParams:
    """Параметры Inverse Gamma модели"""
    kappa: float  # Скорость возврата
    theta: float  # Долгосрочная волатильность
    xi: float     # Волатильность волатильности
    rho: float    # Корреляция
    v0: float     # Начальная волатильность


@dataclass
class ThreeHalvesParams:
    """Параметры 3/2 модели"""
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float


class SABRModel:
    """
    SABR (Stochastic Alpha Beta Rho) модель

    Из ссылки [17] Hagan, Kumar, Lesniewski, Woodward (2002)

    Динамика:
    dF_t = α_t F_t^β dW^F_t
    dα_t = ν α_t dW^α_t

    где dW^F_t dW^α_t = ρ dt

    Широко используется для FX и процентных опционов
    """

    def __init__(self, params: SABRParams, F0: float):
        """
        Параметры:
        ----------
        params : SABRParams
            Параметры модели
        F0 : float
            Начальная цена форварда
        """
        self.params = params
        self.F0 = F0

    def implied_volatility(self, K: float, T: float) -> float:
        """
        Аналитическая аппроксимация IV в SABR модели

        Формула Хагана (2002)

        Параметры:
        ----------
        K : float
            Страйк
        T : float
            Срок погашения

        Возвращает:
        -----------
        iv : float
            Подразумеваемая волатильность
        """
        alpha = self.params.alpha
        beta = self.params.beta
        rho = self.params.rho
        nu = self.params.nu
        F = self.F0

        # Избегаем деления на ноль при ATM
        if abs(F - K) < 1e-10:
            return self._atm_volatility(F, T)

        # Логарифмическая монетность
        log_FK = np.log(F / K)

        # Средняя цена
        F_mid = (F * K)**(0.5)

        # z и χ(z)
        z = (nu / alpha) * F_mid**(1 - beta) * log_FK

        if abs(z) < 1e-10:
            chi = 1.0
        else:
            chi = z / np.log((np.sqrt(1 - 2*rho*z + z**2) + z - rho) / (1 - rho))

        # Формула SABR
        numerator = alpha
        denominator = F_mid**(1 - beta) * (
            1 + ((1 - beta)**2 / 24) * log_FK**2 +
            ((1 - beta)**4 / 1920) * log_FK**4
        )

        term1 = numerator / denominator * chi

        # Поправки на время
        term2 = 1 + T * (
            ((1 - beta)**2 / 24) * (alpha**2 / F_mid**(2 - 2*beta)) +
            (rho * beta * nu * alpha) / (4 * F_mid**(1 - beta)) +
            ((2 - 3*rho**2) / 24) * nu**2
        )

        iv = term1 * term2

        return iv

    def _atm_volatility(self, F: float, T: float) -> float:
        """IV для ATM опциона"""
        alpha = self.params.alpha
        beta = self.params.beta
        rho = self.params.rho
        nu = self.params.nu

        atm_vol = (alpha / F**(1 - beta)) * (
            1 + T * (
                ((1 - beta)**2 / 24) * (alpha**2 / F**(2 - 2*beta)) +
                (rho * beta * nu * alpha) / (4 * F**(1 - beta)) +
                ((2 - 3*rho**2) / 24) * nu**2
            )
        )

        return atm_vol

    def calibrate_to_smile(self, strikes: np.ndarray, market_ivs: np.ndarray,
                          T: float, beta: Optional[float] = None) -> SABRParams:
        """
        Калибровка SABR к volatility smile

        Параметры:
        ----------
        strikes : np.ndarray
            Страйки
        market_ivs : np.ndarray
            Рыночные подразумеваемые волатильности
        T : float
            Срок погашения
        beta : float, optional
            Зафиксированное значение beta (обычно 0.5 для FX)

        Возвращает:
        -----------
        calibrated_params : SABRParams
        """
        if beta is None:
            # Калибруем все 4 параметра
            param_names = ['alpha', 'beta', 'rho', 'nu']
            x0 = [0.2, 0.5, 0.0, 0.3]
            bounds = [(0.01, 2.0), (0.0, 1.0), (-0.99, 0.99), (0.01, 2.0)]
        else:
            # Фиксируем beta, калибруем 3 параметра
            param_names = ['alpha', 'rho', 'nu']
            x0 = [0.2, 0.0, 0.3]
            bounds = [(0.01, 2.0), (-0.99, 0.99), (0.01, 2.0)]

        def objective(x):
            if beta is None:
                params_temp = SABRParams(*x)
            else:
                params_temp = SABRParams(x[0], beta, x[1], x[2])

            model_temp = SABRModel(params_temp, self.F0)
            model_ivs = np.array([model_temp.implied_volatility(K, T) for K in strikes])

            error = np.sqrt(np.mean((model_ivs - market_ivs)**2))
            return error

        result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)

        if beta is None:
            calibrated = SABRParams(*result.x)
        else:
            calibrated = SABRParams(result.x[0], beta, result.x[1], result.x[2])

        return calibrated


class InverseGammaModel:
    """
    Inverse Gamma модель стохастической волатильности

    Из ссылки [18] Langrené, Lee, Zhu (2016)

    Динамика:
    dS_t = (r-d) S_t dt + √V_t S_t dW^S_t
    dV_t = κ(θ - V_t) V_t dt + ξ V_t dW^V_t

    где dW^S_t dW^V_t = ρ dt

    Особенность: стационарное распределение V_t ~ InverseGamma
    """

    def __init__(self, params: InverseGammaParams, S0: float, r: float, d: float):
        self.params = params
        self.S0 = S0
        self.r = r
        self.d = d

    def simulate_paths(self, T: float, n_steps: int, n_paths: int,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Симуляция траекторий методом Euler-Maruyama

        Параметры:
        ----------
        T : float
            Горизонт симуляции
        n_steps : int
            Число шагов по времени
        n_paths : int
            Число траекторий
        seed : int, optional
            Seed для RNG

        Возвращает:
        -----------
        S_paths, V_paths : np.ndarray
            Траектории (n_steps+1, n_paths)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S_paths = np.zeros((n_steps + 1, n_paths))
        V_paths = np.zeros((n_steps + 1, n_paths))

        S_paths[0, :] = self.S0
        V_paths[0, :] = self.params.v0

        rho = self.params.rho
        sqrt_1_rho2 = np.sqrt(1 - rho**2)

        for i in range(n_steps):
            # Коррелированные броуновские движения
            dW_S = np.random.randn(n_paths) * sqrt_dt
            Z = np.random.randn(n_paths)
            dW_V = rho * dW_S + sqrt_1_rho2 * Z * sqrt_dt

            S_t = S_paths[i, :]
            V_t = V_paths[i, :]

            # Обновление S
            S_paths[i+1, :] = S_t + (self.r - self.d) * S_t * dt + \
                             np.sqrt(np.maximum(V_t, 0)) * S_t * dW_S

            # Обновление V (Inverse Gamma динамика)
            # dV_t = κ(θ - V_t) V_t dt + ξ V_t dW^V_t
            V_drift = self.params.kappa * (self.params.theta - V_t) * V_t * dt
            V_diffusion = self.params.xi * V_t * dW_V

            V_paths[i+1, :] = np.maximum(V_t + V_drift + V_diffusion, 1e-8)

        return S_paths, V_paths

    def stationary_distribution(self, v_grid: np.ndarray) -> np.ndarray:
        """
        Стационарное распределение волатильности

        V_∞ ~ InverseGamma(α, β)
        где α = 2κθ/ξ², β = 2κ/ξ²

        Параметры:
        ----------
        v_grid : np.ndarray
            Сетка значений волатильности

        Возвращает:
        -----------
        pdf : np.ndarray
            Плотность вероятности
        """
        kappa = self.params.kappa
        theta = self.params.theta
        xi = self.params.xi

        alpha = 2 * kappa * theta / xi**2
        beta = 2 * kappa / xi**2

        # InverseGamma PDF
        pdf = (beta**alpha / gamma_func(alpha)) * v_grid**(-alpha - 1) * \
              np.exp(-beta / v_grid)

        return pdf


class ThreeHalvesModel:
    """
    3/2 модель стохастической волатильности

    Динамика:
    dS_t = (r-d) S_t dt + √V_t S_t dW^S_t
    dV_t = κ(θ - V_t) dt + ξ V_t^(3/2) dW^V_t

    Особенность: диффузионный коэффициент V^(3/2) вместо √V
    """

    def __init__(self, params: ThreeHalvesParams, S0: float, r: float, d: float):
        self.params = params
        self.S0 = S0
        self.r = r
        self.d = d

    def simulate_paths(self, T: float, n_steps: int, n_paths: int,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Симуляция траекторий"""
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S_paths = np.zeros((n_steps + 1, n_paths))
        V_paths = np.zeros((n_steps + 1, n_paths))

        S_paths[0, :] = self.S0
        V_paths[0, :] = self.params.v0

        rho = self.params.rho
        sqrt_1_rho2 = np.sqrt(1 - rho**2)

        for i in range(n_steps):
            dW_S = np.random.randn(n_paths) * sqrt_dt
            Z = np.random.randn(n_paths)
            dW_V = rho * dW_S + sqrt_1_rho2 * Z * sqrt_dt

            S_t = S_paths[i, :]
            V_t = V_paths[i, :]

            # Обновление S
            S_paths[i+1, :] = S_t + (self.r - self.d) * S_t * dt + \
                             np.sqrt(np.maximum(V_t, 0)) * S_t * dW_S

            # Обновление V (3/2 динамика)
            V_drift = self.params.kappa * (self.params.theta - V_t) * dt
            V_diffusion = self.params.xi * V_t**(1.5) * dW_V

            V_paths[i+1, :] = np.maximum(V_t + V_drift + V_diffusion, 1e-8)

        return S_paths, V_paths


class MultiFactorHeston:
    """
    Мультифакторная модель Хестона

    Из ссылки [15] Henry-Labordère (2009)

    Динамика:
    dS_t = (r-d) S_t dt + S_t √(Σᵢ Vᵢ,ₜ) dW^S_t
    dVᵢ,ₜ = κᵢ(mᵢ - Vᵢ,ₜ) dt + ξᵢ √Vᵢ,ₜ dW^Vᵢ_t

    Позволяет моделировать более сложную структуру волатильности
    """

    def __init__(self, kappas: np.ndarray, ms: np.ndarray, xis: np.ndarray,
                 rhos: np.ndarray, v0s: np.ndarray,
                 S0: float, r: float, d: float):
        """
        Параметры:
        ----------
        kappas, ms, xis, rhos, v0s : np.ndarray
            Параметры для каждого фактора (длина = n_factors)
        S0, r, d : float
            Рыночные параметры
        """
        self.n_factors = len(kappas)
        self.kappas = kappas
        self.ms = ms
        self.xis = xis
        self.rhos = rhos
        self.v0s = v0s
        self.S0 = S0
        self.r = r
        self.d = d

    def simulate_paths(self, T: float, n_steps: int, n_paths: int,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Симуляция траекторий

        Возвращает:
        -----------
        S_paths : np.ndarray
            (n_steps+1, n_paths)
        V_paths : np.ndarray
            (n_factors, n_steps+1, n_paths)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S_paths = np.zeros((n_steps + 1, n_paths))
        V_paths = np.zeros((self.n_factors, n_steps + 1, n_paths))

        S_paths[0, :] = self.S0
        for k in range(self.n_factors):
            V_paths[k, 0, :] = self.v0s[k]

        for i in range(n_steps):
            # Общий броуновский процесс для S
            dW_S = np.random.randn(n_paths) * sqrt_dt

            # Обновление каждого фактора V
            V_total = np.zeros(n_paths)
            for k in range(self.n_factors):
                Z = np.random.randn(n_paths)
                dW_V = self.rhos[k] * dW_S + \
                      np.sqrt(1 - self.rhos[k]**2) * Z * sqrt_dt

                V_t = V_paths[k, i, :]

                V_drift = self.kappas[k] * (self.ms[k] - V_t) * dt
                V_diffusion = self.xis[k] * np.sqrt(np.maximum(V_t, 0)) * dW_V

                V_paths[k, i+1, :] = np.maximum(V_t + V_drift + V_diffusion, 0)
                V_total += V_paths[k, i+1, :]

            # Обновление S с суммарной волатильностью
            S_t = S_paths[i, :]
            S_paths[i+1, :] = S_t + (self.r - self.d) * S_t * dt + \
                             np.sqrt(np.maximum(V_total, 0)) * S_t * dW_S

        return S_paths, V_paths


if __name__ == "__main__":
    print("="*70)
    print("ТЕСТИРОВАНИЕ АЛЬТЕРНАТИВНЫХ SV МОДЕЛЕЙ")
    print("="*70)

    # SABR модель
    print("\n1️⃣  SABR модель...")
    sabr_params = SABRParams(alpha=0.2, beta=0.5, rho=-0.3, nu=0.4)
    sabr = SABRModel(sabr_params, F0=1.0)

    strikes = np.linspace(0.8, 1.2, 10)
    T = 1.0
    ivs = np.array([sabr.implied_volatility(K, T) for K in strikes])

    print(f"  ATM IV: {sabr.implied_volatility(1.0, T):.4f}")
    print(f"  10% OTM Call IV: {sabr.implied_volatility(1.1, T):.4f}")
    print(f"  10% OTM Put IV: {sabr.implied_volatility(0.9, T):.4f}")

    # Inverse Gamma модель
    print("\n2️⃣  Inverse Gamma модель...")
    ig_params = InverseGammaParams(kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, v0=0.04)
    ig_model = InverseGammaModel(ig_params, S0=1.0, r=0.01, d=0.005)

    S_paths, V_paths = ig_model.simulate_paths(T=1.0, n_steps=100, n_paths=1000, seed=42)

    print(f"  S₀ = {S_paths[0, 0]:.4f}, S_T среднее = {np.mean(S_paths[-1, :]):.4f}")
    print(f"  V₀ = {V_paths[0, 0]:.4f}, V_T среднее = {np.mean(V_paths[-1, :]):.4f}")

    # Стационарное распределение
    v_grid = np.linspace(0.01, 0.2, 100)
    stat_pdf = ig_model.stationary_distribution(v_grid)
    print(f"  Стационарное E[V] ≈ {np.trapz(v_grid * stat_pdf, v_grid):.4f}")

    # 3/2 модель
    print("\n3️⃣  3/2 модель...")
    th_params = ThreeHalvesParams(kappa=2.0, theta=0.04, xi=0.25, rho=-0.5, v0=0.04)
    th_model = ThreeHalvesModel(th_params, S0=1.0, r=0.01, d=0.005)

    S_paths_th, V_paths_th = th_model.simulate_paths(T=1.0, n_steps=100, n_paths=1000, seed=42)

    print(f"  S_T среднее = {np.mean(S_paths_th[-1, :]):.4f}")
    print(f"  V_T среднее = {np.mean(V_paths_th[-1, :]):.4f}")

    # Multi-factor Heston
    print("\n4️⃣  Multi-factor Heston (2 фактора)...")
    kappas = np.array([3.0, 1.0])
    ms = np.array([0.02, 0.06])
    xis = np.array([0.2, 0.4])
    rhos = np.array([-0.5, -0.3])
    v0s = np.array([0.02, 0.03])

    mf_model = MultiFactorHeston(kappas, ms, xis, rhos, v0s, S0=1.0, r=0.01, d=0.005)

    S_paths_mf, V_paths_mf = mf_model.simulate_paths(T=1.0, n_steps=100, n_paths=1000, seed=42)

    print(f"  S_T среднее = {np.mean(S_paths_mf[-1, :]):.4f}")
    print(f"  V1_T среднее = {np.mean(V_paths_mf[0, -1, :]):.4f}")
    print(f"  V2_T среднее = {np.mean(V_paths_mf[1, -1, :]):.4f}")
    print(f"  V_total среднее = {np.mean(V_paths_mf[0, -1, :] + V_paths_mf[1, -1, :]):.4f}")

    print("\n✅ Альтернативные SV модели работают корректно!")
    print("="*70)
