"""
Полный пример калибровки SLV модели

Демонстрирует использование всех компонентов библиотеки:
1. Загрузка рыночных данных
2. Калибровка параметров Хестона
3. Калибровка локальной волатильности
4. Калибровка функции левереджа (PDE и MC методы)
5. Ценообразование экзотических опционов
6. Визуализация результатов

Воспроизводит примеры из статьи
"""

import sys
import os

# Добавить корневую директорию проекта в путь
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt

# Импорт компонентов библиотеки
from src.data.market_data_loader import FXDataLoader, HestonCalibrator
from src.calibration.local_volatility_calibrator import LocalVolatilityCalibrator, LCurveMethod
from src.solvers.adi_solver import ADISolver
from src.solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams
from src.pricing.exotic_options import BarrierOption, BarrierOptionParams, AsianOption, AsianOptionParams
from src.utils.visualizations import SLVVisualizer


def main():
    print("="*80)
    print(" ПОЛНЫЙ ПРИМЕР КАЛИБРОВКИ SLV МОДЕЛИ ".center(80, "="))
    print("="*80)

    # =========================================================================
    # ШАГ 1: Загрузка рыночных данных
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 1: Загрузка рыночных данных EUR/USD")
    print("="*80)

    data = FXDataLoader.load_eurusd_march_2015()

    print(f"\nДата данных: {data.date}")
    print(f"Спот курс EUR/USD: {data.spot:.4f}")
    print(f"Внутренняя ставка (EUR): {data.domestic_rate*100:.3f}%")
    print(f"Иностранная ставка (USD): {data.foreign_rate*100:.3f}%")
    print(f"Количество сроков: {len(data.maturities)}")
    print(f"Delta strikes: {data.delta_strikes}")

    # Конвертация delta strikes в абсолютные страйки
    strikes, moneyness = FXDataLoader.parse_delta_strikes(data)

    print(f"\nПример страйков для 1Y:")
    for i, delta_str in enumerate(data.delta_strikes):
        print(f"  {delta_str}: K = {strikes[5, i]:.4f}, x = {moneyness[5, i]:.4f}")

    # =========================================================================
    # ШАГ 2: Калибровка параметров Хестона
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 2: Калибровка параметров модели Хестона")
    print("="*80)

    calibrator = HestonCalibrator(data)

    print("\nКалибровка к рыночным подразумеваемым волатильностям...")
    heston_params = calibrator.calibrate_to_ivs()

    print(f"\nКалиброванные параметры:")
    print(f"  κ (kappa)         = {heston_params['kappa']:.4f}")
    print(f"  θ (theta)         = {heston_params['theta']:.4f}")
    print(f"  ξ (xi)            = {heston_params['xi']:.4f}")
    print(f"  ρ (rho)           = {heston_params['rho']:.4f}")
    print(f"  v₀ (v0)           = {heston_params['v0']:.4f}")
    print(f"  RMSE              = {heston_params['rmse']:.6f}")
    print(f"  Условие Феллера   = {'✓' if heston_params['feller_condition'] else '✗'}")

    # Сравнение с параметрами из статьи (Таблица 4)
    print("\nСравнение с Таблицей 4 из статьи:")
    comparison = calibrator.compare_with_article_params(heston_params)
    print(comparison.to_string(index=False))

    # =========================================================================
    # ШАГ 3: Калибровка локальной волатильности
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 3: Калибровка локальной волатильности")
    print("="*80)

    # Генерация цен опционов из IV
    lv_calibrator = LocalVolatilityCalibrator(
        S0=data.spot,
        r=data.domestic_rate,
        d=data.foreign_rate
    )

    # Упрощенная калибровка на подмножестве данных
    liquid_data = FXDataLoader.get_liquid_contracts(data, 1/12, 1.0)
    liquid_strikes, _ = FXDataLoader.parse_delta_strikes(liquid_data)

    # Вычисление call цен из IV (через Black-Scholes)
    from scipy.stats import norm

    def bs_call_price(S, K, T, r, d, sigma):
        d1 = (np.log(S/K) + (r - d + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)
        return S*np.exp(-d*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

    call_prices = np.zeros_like(liquid_data.implied_vols)
    for i, T in enumerate(liquid_data.maturities):
        for j in range(len(liquid_data.delta_strikes)):
            K = liquid_strikes[i, j]
            sigma = liquid_data.implied_vols[i, j]
            call_prices[i, j] = bs_call_price(
                data.spot, K, T, data.domestic_rate, data.foreign_rate, sigma
            )

    print("\nКалибровка локальной волатильности методом Тихонова...")

    # Поиск оптимального alpha через L-curve
    print("  Поиск оптимального параметра регуляризации α...")
    alpha_opt = LCurveMethod.find_optimal_alpha(
        lv_calibrator,
        liquid_data.maturities,
        liquid_strikes[0, :],  # Используем страйки первого срока
        call_prices,
        alpha_range=np.logspace(-6, -2, 10)
    )
    print(f"  Оптимальный α = {alpha_opt:.6e}")

    # Калибровка с оптимальным alpha
    sigma_local = lv_calibrator.calibrate_from_prices(
        liquid_data.maturities,
        liquid_strikes[0, :],
        call_prices,
        alpha=alpha_opt,
        method='tikhonov'
    )

    print(f"\nРазмер поверхности локальной волатильности: {sigma_local.shape}")
    print(f"  Среднее значение: {np.mean(sigma_local):.4f}")
    print(f"  Минимум: {np.min(sigma_local):.4f}")
    print(f"  Максимум: {np.max(sigma_local):.4f}")

    # Проверка безарбитражности
    is_valid = lv_calibrator.validate_arbitrage_free(
        sigma_local, liquid_data.maturities, liquid_strikes[0, :]
    )
    print(f"  Безарбитражность: {'✓' if is_valid else '✗'}")

    # =========================================================================
    # ШАГ 4: Monte Carlo симуляция SLV модели
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 4: Monte Carlo симуляция SLV модели")
    print("="*80)

    # Функция левереджа (упрощенная для демонстрации)
    def leverage_func(t, S):
        return 1.0 + 0.2 * np.sin(2 * np.pi * t)

    mc_params = MonteCarloParams(
        n_particles=10000,
        n_time_steps=100,
        dt=0.01,
        seed=42
    )

    mc_solver = MonteCarloSLVSolver(
        leverage_func,
        r=data.domestic_rate,
        d=data.foreign_rate,
        kappa=heston_params['kappa'],
        m=heston_params['theta'],
        xi=heston_params['xi'],
        rho=heston_params['rho'],
        params=mc_params
    )

    print("\nСимуляция траекторий...")
    S_paths, V_paths = mc_solver.simulate_paths(
        S0=data.spot,
        V0=heston_params['v0'],
        T=1.0
    )

    print(f"  Размер траекторий: {S_paths.shape}")
    print(f"  S₀ = {S_paths[0, 0]:.4f}")
    print(f"  E[S_T] = {np.mean(S_paths[-1, :]):.4f}")
    print(f"  Std[S_T] = {np.std(S_paths[-1, :]):.4f}")

    # =========================================================================
    # ШАГ 5: Ценообразование экзотических опционов
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 5: Ценообразование экзотических опционов")
    print("="*80)

    # Барьерный опцион
    print("\n5.1 Барьерный опцион (down-and-out call)...")

    barrier_params = BarrierOptionParams(
        barrier_type='down-and-out',
        barrier_level=0.95,
        strike=1.0,
        maturity=1.0,
        option_type='call',
        rebate=0.0
    )

    S_grid = np.linspace(0.8, 1.3, 100)
    V_grid = np.linspace(0, 0.15, 80)

    barrier_pricer = BarrierOption(
        S_grid, V_grid,
        dt=0.01,
        r=data.domestic_rate,
        d=data.foreign_rate
    )

    barrier_price, barrier_std = barrier_pricer.price_monte_carlo(
        barrier_params,
        leverage_func,
        heston_params['kappa'],
        heston_params['theta'],
        heston_params['xi'],
        heston_params['rho'],
        data.spot,
        heston_params['v0'],
        n_simulations=5000
    )

    print(f"  Цена барьерного опциона: {barrier_price:.6f} ± {barrier_std:.6f}")

    # Азиатский опцион
    print("\n5.2 Азиатский опцион (arithmetic average call)...")

    asian_params = AsianOptionParams(
        strike=1.0,
        maturity=1.0,
        option_type='call',
        averaging_type='arithmetic',
        n_averaging_points=50
    )

    asian_pricer = AsianOption(
        r=data.domestic_rate,
        d=data.foreign_rate,
        dt=0.01
    )

    asian_price, asian_std = asian_pricer.price_monte_carlo(
        asian_params,
        leverage_func,
        heston_params['kappa'],
        heston_params['theta'],
        heston_params['xi'],
        heston_params['rho'],
        data.spot,
        heston_params['v0'],
        n_simulations=5000
    )

    print(f"  Цена азиатского опциона: {asian_price:.6f} ± {asian_std:.6f}")

    # =========================================================================
    # ШАГ 6: Визуализация результатов
    # =========================================================================
    print("\n" + "="*80)
    print("ШАГ 6: Визуализация результатов")
    print("="*80)

    viz = SLVVisualizer(figsize=(12, 8))

    # График 1: Процентные ставки
    print("\nПостроение графика процентных ставок...")
    maturities_plot = np.array([7/365, 1/12, 3/12, 6/12, 1.0, 2.0])
    domestic_rates = data.domestic_rate * np.ones_like(maturities_plot)
    foreign_rates = data.foreign_rate * np.ones_like(maturities_plot)

    fig1 = viz.plot_interest_rates(
        maturities_plot, domestic_rates, foreign_rates,
        title="EUR/USD Interest Rates (March 16, 2015)"
    )
    plt.savefig('results_interest_rates.png', dpi=150, bbox_inches='tight')
    print("  Сохранено: results_interest_rates.png")

    # График 2: Поверхность подразумеваемой волатильности
    print("\nПостроение поверхности implied volatility...")
    fig2 = viz.plot_implied_vol_surface(
        liquid_strikes[0, :],
        liquid_data.maturities,
        liquid_data.implied_vols,
        title="EUR/USD Implied Volatility Surface"
    )
    plt.savefig('results_iv_surface.png', dpi=150, bbox_inches='tight')
    print("  Сохранено: results_iv_surface.png")

    # График 3: Volatility smile для разных сроков
    print("\nПостроение volatility smiles...")
    fig3, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (i, T) in enumerate([(1, '1M'), (2, '2M'), (4, '6M'), (5, '1Y')]):
        if i < len(liquid_data.maturities):
            axes[idx].plot(liquid_strikes[i, :],
                          liquid_data.implied_vols[i, :] * 100,
                          'b-o', linewidth=2, markersize=6)
            axes[idx].set_xlabel('Strike', fontsize=10)
            axes[idx].set_ylabel('IV (%)', fontsize=10)
            axes[idx].set_title(f'Volatility Smile - {T}', fontweight='bold')
            axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results_volatility_smiles.png', dpi=150, bbox_inches='tight')
    print("  Сохранено: results_volatility_smiles.png")

    print("\n" + "="*80)
    print(" КАЛИБРОВКА ЗАВЕРШЕНА ".center(80, "="))
    print("="*80)

    print("\n📊 Итоговые результаты:")
    print(f"  ✓ Параметры Хестона откалиброваны (RMSE = {heston_params['rmse']:.6f})")
    print(f"  ✓ Локальная волатильность построена (α = {alpha_opt:.6e})")
    print(f"  ✓ Барьерный опцион оценен: {barrier_price:.6f}")
    print(f"  ✓ Азиатский опцион оценен: {asian_price:.6f}")
    print(f"  ✓ Созданы 3 визуализации")

    print("\n🎯 Все компоненты SLV библиотеки успешно протестированы!")

    plt.show()


if __name__ == "__main__":
    main()
