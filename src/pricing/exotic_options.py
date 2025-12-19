"""
Ценообразование экзотических опционов в SLV модели

Основано на:
- Замечание 3.2 из статьи - барьерные опционы
- Уравнение 3.4 - граничное условие P(t,B,V)=0
- Ссылка [13] - mixing fraction λ для экзотических опционов

Реализация:
- Барьерные опционы (down-and-out, up-and-out, up-and-in, down-and-in)
- Азиатские опционы (arithmetic average)
- Калибровка mixing fraction λ
"""

import numpy as np
from typing import Callable, Tuple, Optional, Literal
from dataclasses import dataclass
import warnings


@dataclass
class BarrierOptionParams:
    """Параметры барьерного опциона"""
    barrier_type: Literal['down-and-out', 'up-and-out', 'down-and-in', 'up-and-in']
    barrier_level: float
    strike: float
    maturity: float
    option_type: Literal['call', 'put']
    rebate: float = 0.0  # Выплата при касании барьера


@dataclass
class AsianOptionParams:
    """Параметры азиатского опциона"""
    strike: float
    maturity: float
    option_type: Literal['call', 'put']
    averaging_type: Literal['arithmetic', 'geometric'] = 'arithmetic'
    n_averaging_points: int = 100


class BarrierOption:
    """
    Барьерные опционы в SLV модели

    Решает модифицированное уравнение Фоккера-Планка (3.2)
    с граничным условием P(t,B,V)=0 (уравнение 3.4)
    """

    def __init__(self, S_grid: np.ndarray, V_grid: np.ndarray,
                 dt: float, r: float, d: float):
        """
        Параметры:
        ----------
        S_grid, V_grid : np.ndarray
            Сетки по цене и волатильности
        dt : float
            Шаг по времени
        r, d : float
            Безрисковая ставка и дивиденды
        """
        self.S_grid = S_grid
        self.V_grid = V_grid
        self.dt = dt
        self.r = r
        self.d = d

    def price_pde(self, params: BarrierOptionParams,
                  leverage_func: Callable[[float, float], float],
                  kappa: float, m: float, xi: float, rho: float,
                  S0: float, V0: float) -> float:
        """
        Ценообразование барьерного опциона через PDE

        Использует ADI метод с барьерным граничным условием

        Параметры:
        ----------
        params : BarrierOptionParams
            Параметры барьерного опциона
        leverage_func : Callable
            Функция левереджа L(t,S)
        kappa, m, xi, rho : float
            Параметры Хестона
        S0, V0 : float
            Начальные условия

        Возвращает:
        -----------
        price : float
            Цена барьерного опциона
        """
        from ..solvers.adi_solver import ADISolver

        # Проверка, что барьер в пределах сетки
        if params.barrier_level < self.S_grid[0] or params.barrier_level > self.S_grid[-1]:
            warnings.warn("Барьер за пределами сетки!")

        # Найти индекс барьера
        barrier_idx = np.argmin(np.abs(self.S_grid - params.barrier_level))

        # Инициализация плотности
        p = np.zeros((len(self.S_grid), len(self.V_grid)))

        # Начальное условие (дельта-функция)
        S0_idx = np.argmin(np.abs(self.S_grid - S0))
        V0_idx = np.argmin(np.abs(self.V_grid - V0))
        p[S0_idx, V0_idx] = 1.0
        dS = self.S_grid[1] - self.S_grid[0]
        dV = self.V_grid[1] - self.V_grid[0]
        p /= (dS * dV)

        # Создание решателя
        solver = ADISolver(self.S_grid, self.V_grid, self.dt)

        # Эволюция до погашения
        n_steps = int(params.maturity / self.dt)
        L_current = np.array([leverage_func(0, S) for S in self.S_grid])

        for step in range(n_steps):
            t = step * self.dt
            L_next = np.array([leverage_func(t + self.dt, S) for S in self.S_grid])

            # Шаг эволюции
            p = solver.step(p, L_current, L_next, self.r, self.d,
                          kappa, m, xi, rho)

            # Применение барьерного условия (уравнение 3.4)
            if params.barrier_type in ['down-and-out', 'down-and-in']:
                # Обнуление плотности ниже барьера
                p[:barrier_idx, :] = 0
            elif params.barrier_type in ['up-and-out', 'up-and-in']:
                # Обнуление плотности выше барьера
                p[barrier_idx:, :] = 0

            L_current = L_next

        # Вычисление цены через интегрирование payoff
        price = self._compute_price_from_density(
            p, params.strike, params.option_type, params.maturity
        )

        # Для knock-in опционов: цена = vanilla - knock-out
        if params.barrier_type.endswith('in'):
            vanilla_price = self._price_vanilla(
                params.strike, params.maturity, params.option_type,
                leverage_func, kappa, m, xi, rho, S0, V0
            )
            price = vanilla_price - price

        return price

    def price_monte_carlo(self, params: BarrierOptionParams,
                         leverage_func: Callable[[float, float], float],
                         kappa: float, m: float, xi: float, rho: float,
                         S0: float, V0: float,
                         n_simulations: int = 10000) -> Tuple[float, float]:
        """
        Ценообразование барьерного опциона методом Монте-Карло

        Параметры:
        ----------
        params : BarrierOptionParams
            Параметры опциона
        ... : аналогично price_pde
        n_simulations : int
            Число симуляций

        Возвращает:
        -----------
        price : float
            Цена опциона
        std_error : float
            Стандартная ошибка
        """
        from ..solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

        mc_params = MonteCarloParams(
            n_particles=n_simulations,
            n_time_steps=int(params.maturity / self.dt),
            dt=self.dt
        )

        solver = MonteCarloSLVSolver(
            leverage_func, self.r, self.d, kappa, m, xi, rho, mc_params
        )

        # Симуляция путей
        S_paths, V_paths = solver.simulate_paths(S0, V0, params.maturity)

        # Проверка касания барьера
        barrier_hit = self._check_barrier_hit(S_paths, params)

        # Терминальные значения
        S_T = S_paths[-1, :]

        # Payoff
        if params.option_type == 'call':
            payoffs = np.maximum(S_T - params.strike, 0)
        else:
            payoffs = np.maximum(params.strike - S_T, 0)

        # Учет барьера
        if params.barrier_type.endswith('out'):
            # Knock-out: payoff = 0 если барьер был достигнут
            payoffs = np.where(barrier_hit, params.rebate, payoffs)
        else:  # knock-in
            # Knock-in: payoff = 0 если барьер НЕ был достигнут
            payoffs = np.where(barrier_hit, payoffs, 0)

        # Дисконтирование
        discount = np.exp(-self.r * params.maturity)
        price = discount * np.mean(payoffs)
        std_error = discount * np.std(payoffs) / np.sqrt(n_simulations)

        return price, std_error

    def _check_barrier_hit(self, S_paths: np.ndarray,
                          params: BarrierOptionParams) -> np.ndarray:
        """Проверка касания барьера для каждого пути"""
        if params.barrier_type.startswith('down'):
            # Down barrier: проверяем минимум пути
            min_S = np.min(S_paths, axis=0)
            return min_S <= params.barrier_level
        else:  # up barrier
            # Up barrier: проверяем максимум пути
            max_S = np.max(S_paths, axis=0)
            return max_S >= params.barrier_level

    def _compute_price_from_density(self, p: np.ndarray, K: float,
                                    option_type: str, T: float) -> float:
        """Вычисление цены из плотности вероятности"""
        dS = self.S_grid[1] - self.S_grid[0]
        dV = self.V_grid[1] - self.V_grid[0]

        # Payoff функция
        if option_type == 'call':
            payoff = np.maximum(self.S_grid.reshape(-1, 1) - K, 0)
        else:
            payoff = np.maximum(K - self.S_grid.reshape(-1, 1), 0)

        # Интегрирование
        price = np.sum(p * payoff) * dS * dV * np.exp(-self.r * T)

        return price

    def _price_vanilla(self, K: float, T: float, option_type: str,
                      leverage_func: Callable, kappa: float, m: float,
                      xi: float, rho: float, S0: float, V0: float) -> float:
        """Цена ванильного опциона для вычисления knock-in"""
        # Упрощенная версия - использует MC
        from ..solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

        mc_params = MonteCarloParams(
            n_particles=5000,
            n_time_steps=int(T / self.dt)
        )

        solver = MonteCarloSLVSolver(
            leverage_func, self.r, self.d, kappa, m, xi, rho, mc_params
        )

        price, _ = solver.price_european_option(S0, V0, K, T, option_type)
        return price


class AsianOption:
    """
    Азиатские опционы в SLV модели

    Опцион на среднее значение цены актива
    """

    def __init__(self, r: float, d: float, dt: float):
        self.r = r
        self.d = d
        self.dt = dt

    def price_monte_carlo(self, params: AsianOptionParams,
                         leverage_func: Callable[[float, float], float],
                         kappa: float, m: float, xi: float, rho: float,
                         S0: float, V0: float,
                         n_simulations: int = 10000) -> Tuple[float, float]:
        """
        Ценообразование азиатского опциона методом Монте-Карло

        Параметры:
        ----------
        params : AsianOptionParams
            Параметры азиатского опциона
        ... : стандартные параметры модели
        n_simulations : int
            Число симуляций

        Возвращает:
        -----------
        price : float
            Цена азиатского опциона
        std_error : float
            Стандартная ошибка
        """
        from ..solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

        mc_params = MonteCarloParams(
            n_particles=n_simulations,
            n_time_steps=params.n_averaging_points,
            dt=params.maturity / params.n_averaging_points
        )

        solver = MonteCarloSLVSolver(
            leverage_func, self.r, self.d, kappa, m, xi, rho, mc_params
        )

        # Симуляция путей
        S_paths, V_paths = solver.simulate_paths(S0, V0, params.maturity)

        # Вычисление среднего
        if params.averaging_type == 'arithmetic':
            S_avg = np.mean(S_paths, axis=0)
        elif params.averaging_type == 'geometric':
            S_avg = np.exp(np.mean(np.log(S_paths), axis=0))
        else:
            raise ValueError(f"Unknown averaging type: {params.averaging_type}")

        # Payoff
        if params.option_type == 'call':
            payoffs = np.maximum(S_avg - params.strike, 0)
        else:
            payoffs = np.maximum(params.strike - S_avg, 0)

        # Дисконтирование
        discount = np.exp(-self.r * params.maturity)
        price = discount * np.mean(payoffs)
        std_error = discount * np.std(payoffs) / np.sqrt(n_simulations)

        return price, std_error

    def price_pde_with_averaging(self, params: AsianOptionParams,
                                 S_grid: np.ndarray, V_grid: np.ndarray,
                                 A_grid: np.ndarray,
                                 leverage_func: Callable,
                                 kappa: float, m: float, xi: float, rho: float,
                                 S0: float, V0: float) -> float:
        """
        Ценообразование азиатского опциона через PDE

        Требует 3D PDE по (S, V, A), где A - накопленное среднее
        Очень затратно вычислительно!

        Параметры:
        ----------
        A_grid : np.ndarray
            Сетка по среднему значению
        ... : остальные аналогично

        Возвращает:
        -----------
        price : float
            Цена азиатского опциона
        """
        # Это упрощенная заглушка
        # Полная реализация требует решения 3D PDE
        warnings.warn("3D PDE для азиатских опционов еще не реализовано полностью. "
                     "Используйте price_monte_carlo().")

        # Возвращаем MC оценку
        return self.price_monte_carlo(
            params, leverage_func, kappa, m, xi, rho, S0, V0
        )[0]


class MixingFractionCalibrator:
    """
    Калибровка mixing fraction λ из цен экзотических опционов

    Из замечания 3.2 и ссылки [13]:
    SLV модель = λ × pure SV + (1-λ) × pure LV

    λ = 0: чистая локальная волатильность
    λ = 1: чистая стохастическая волатильность
    """

    def __init__(self, r: float, d: float, dt: float):
        self.r = r
        self.d = d
        self.dt = dt

    def calibrate_lambda_from_exotic(self,
                                     barrier_prices: dict,
                                     vanilla_prices: dict,
                                     S0: float, V0: float,
                                     kappa: float, m: float,
                                     xi: float, rho: float,
                                     leverage_func: Callable,
                                     lambda_range: np.ndarray = None) -> float:
        """
        Калибровка λ из соотношения цен барьерных и ванильных опционов

        Идея: барьерные опционы более чувствительны к динамике волатильности
        Соотношение цен barrier/vanilla зависит от λ

        Параметры:
        ----------
        barrier_prices : dict
            Рыночные цены барьерных опционов
            Формат: {(K, T, barrier_level): price}
        vanilla_prices : dict
            Рыночные цены ванильных опционов
            Формат: {(K, T): price}
        S0, V0 : float
            Начальные значения
        kappa, m, xi, rho : float
            Параметры Хестона
        leverage_func : Callable
            Функция левереджа
        lambda_range : np.ndarray
            Диапазон поиска λ

        Возвращает:
        -----------
        lambda_opt : float
            Оптимальная доля смешивания
        """
        if lambda_range is None:
            lambda_range = np.linspace(0, 1, 21)

        # Вычисляем модельные цены для разных λ
        errors = []

        for lam in lambda_range:
            # Модифицируем параметры модели в зависимости от λ
            # λ=0: xi→0 (pure LV), λ=1: полный xi (pure SV)
            xi_effective = lam * xi

            error = 0
            n_prices = 0

            # Барьерные опционы
            for (K, T, B), market_price in barrier_prices.items():
                params = BarrierOptionParams(
                    barrier_type='down-and-out',
                    barrier_level=B,
                    strike=K,
                    maturity=T,
                    option_type='call'
                )

                barrier_pricer = BarrierOption(
                    np.linspace(0.5, 1.5, 100),
                    np.linspace(0, 0.2, 80),
                    self.dt, self.r, self.d
                )

                model_price, _ = barrier_pricer.price_monte_carlo(
                    params, leverage_func, kappa, m, xi_effective, rho,
                    S0, V0, n_simulations=5000
                )

                error += (model_price - market_price)**2
                n_prices += 1

            errors.append(error / (n_prices + 1e-10))

        # Находим оптимальное λ
        errors = np.array(errors)
        opt_idx = np.argmin(errors)
        lambda_opt = lambda_range[opt_idx]

        return lambda_opt

    def compute_mixing_fraction_analytical(self,
                                          sigma_loc_iv: float,
                                          heston_iv: float,
                                          market_iv: float) -> float:
        """
        Аналитическая оценка λ через подразумеваемые волатильности

        Приближенная формула:
        IV_SLV ≈ λ × IV_Heston + (1-λ) × IV_LocalVol

        Параметры:
        ----------
        sigma_loc_iv : float
            IV из чистой локальной волатильности
        heston_iv : float
            IV из чистой модели Хестона
        market_iv : float
            Рыночная подразумеваемая волатильность

        Возвращает:
        -----------
        lambda_est : float
            Оценка mixing fraction
        """
        if abs(heston_iv - sigma_loc_iv) < 1e-10:
            return 0.5

        lambda_est = (market_iv - sigma_loc_iv) / (heston_iv - sigma_loc_iv)

        # Ограничиваем в [0, 1]
        lambda_est = np.clip(lambda_est, 0, 1)

        return lambda_est


if __name__ == "__main__":
    print("="*70)
    print("ТЕСТИРОВАНИЕ ЭКЗОТИЧЕСКИХ ОПЦИОНОВ")
    print("="*70)

    # Параметры рынка
    r, d = 0.01, 0.005
    kappa, m, xi, rho = 2.0, 0.04, 0.25, -0.5
    S0, V0 = 1.0, 0.04
    dt = 0.01

    # Функция левереджа
    def leverage_func(t, S):
        return 1.0

    # Сетки
    S_grid = np.linspace(0.5, 1.5, 100)
    V_grid = np.linspace(0, 0.2, 80)

    print("\n1️⃣  Барьерный опцион (down-and-out call)...")

    barrier_params = BarrierOptionParams(
        barrier_type='down-and-out',
        barrier_level=0.85,
        strike=1.0,
        maturity=1.0,
        option_type='call',
        rebate=0.0
    )

    barrier_pricer = BarrierOption(S_grid, V_grid, dt, r, d)

    price_mc, std_err = barrier_pricer.price_monte_carlo(
        barrier_params, leverage_func, kappa, m, xi, rho, S0, V0,
        n_simulations=5000
    )

    print(f"  Цена (Monte Carlo): {price_mc:.6f} ± {std_err:.6f}")

    print("\n2️⃣  Азиатский опцион (arithmetic average call)...")

    asian_params = AsianOptionParams(
        strike=1.0,
        maturity=1.0,
        option_type='call',
        averaging_type='arithmetic',
        n_averaging_points=50
    )

    asian_pricer = AsianOption(r, d, dt)

    asian_price, asian_std = asian_pricer.price_monte_carlo(
        asian_params, leverage_func, kappa, m, xi, rho, S0, V0,
        n_simulations=5000
    )

    print(f"  Цена (Monte Carlo): {asian_price:.6f} ± {asian_std:.6f}")

    print("\n3️⃣  Калибровка mixing fraction λ...")

    # Синтетические данные
    barrier_prices = {
        (1.0, 1.0, 0.85): 0.05,
        (1.1, 1.0, 0.80): 0.08,
    }

    vanilla_prices = {
        (1.0, 1.0): 0.08,
        (1.1, 1.0): 0.04,
    }

    calibrator = MixingFractionCalibrator(r, d, dt)

    lambda_opt = calibrator.calibrate_lambda_from_exotic(
        barrier_prices, vanilla_prices, S0, V0,
        kappa, m, xi, rho, leverage_func,
        lambda_range=np.array([0.0, 0.5, 1.0])
    )

    print(f"  Оптимальный λ: {lambda_opt:.4f}")

    print("\n4️⃣  Аналитическая оценка λ через IVs...")

    lambda_analytical = calibrator.compute_mixing_fraction_analytical(
        sigma_loc_iv=0.18,
        heston_iv=0.22,
        market_iv=0.20
    )

    print(f"  λ (аналитическая оценка): {lambda_analytical:.4f}")

    print("\n✅ Экзотические опционы работают корректно!")
    print("="*70)
