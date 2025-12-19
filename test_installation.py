#!/usr/bin/env python3
"""
Быстрый тест установки SLV Calibration Library
Проверяет все зависимости и модули
"""

import sys

def test_dependencies():
    """Проверка базовых зависимостей"""
    print("="*60)
    print("Проверка зависимостей...")
    print("="*60)

    dependencies = {
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'matplotlib': 'Matplotlib',
        'pandas': 'Pandas'
    }

    failed = []

    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"✓ {name} работает")
        except ImportError:
            print(f"✗ {name} НЕ УСТАНОВЛЕН")
            failed.append(name)

    if failed:
        print(f"\n❌ Не установлены: {', '.join(failed)}")
        print("Запустите: pip3 install -r requirements.txt")
        return False

    return True


def test_modules():
    """Проверка импорта модулей библиотеки"""
    print("\n" + "="*60)
    print("Проверка модулей библиотеки...")
    print("="*60)

    modules = [
        ('src.calibration.local_volatility_calibrator', 'Local Volatility Calibrator'),
        ('src.solvers.adi_solver', 'ADI Solver'),
        ('src.solvers.monte_carlo_solver', 'Monte Carlo Solver'),
        ('src.pricing.exotic_options', 'Exotic Options'),
        ('src.models.sv_models', 'SV Models'),
        ('src.data.market_data_loader', 'Market Data Loader'),
        ('src.utils.visualizations', 'Visualizations'),
    ]

    failed = []

    for module, name in modules:
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name} - ОШИБКА: {str(e)}")
            failed.append(name)

    if failed:
        print(f"\n❌ Ошибки импорта: {', '.join(failed)}")
        print("Проверьте структуру проекта и __init__.py файлы")
        return False

    return True


def test_basic_functionality():
    """Тест базового функционала"""
    print("\n" + "="*60)
    print("Тест базового функционала...")
    print("="*60)

    try:
        import numpy as np
        from src.models.sv_models import SABRModel, SABRParams

        # Создание SABR модели
        sabr = SABRModel(SABRParams(alpha=0.2, beta=0.5, rho=-0.3, nu=0.4), F0=1.0)

        # Вычисление IV
        iv = sabr.implied_volatility(K=1.0, T=1.0)

        print(f"✓ SABR модель работает (ATM IV = {iv:.4f})")

    except Exception as e:
        print(f"✗ Ошибка: {str(e)}")
        return False

    try:
        from src.data.market_data_loader import FXDataLoader

        # Загрузка данных
        data = FXDataLoader.load_eurusd_march_2015()

        print(f"✓ Market Data Loader работает (Spot = {data.spot:.4f})")

    except Exception as e:
        print(f"✗ Ошибка: {str(e)}")
        return False

    try:
        from src.solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

        # Быстрая MC симуляция
        mc_params = MonteCarloParams(n_particles=100, n_time_steps=10, seed=42)

        def leverage(t, S):
            return 1.0

        solver = MonteCarloSLVSolver(
            leverage, r=0.01, d=0.005,
            kappa=2.0, m=0.04, xi=0.25, rho=-0.5,
            params=mc_params
        )

        S_paths, V_paths = solver.simulate_paths(S0=1.0, V0=0.04, T=0.1)

        print(f"✓ Monte Carlo работает (100 путей симулировано)")

    except Exception as e:
        print(f"✗ Ошибка: {str(e)}")
        return False

    return True


def main():
    """Главная функция тестирования"""
    print("\n" + "="*60)
    print("  SLV CALIBRATION LIBRARY - ТЕСТ УСТАНОВКИ")
    print("="*60)

    # Проверка Python версии
    python_version = sys.version_info
    print(f"\nPython версия: {python_version.major}.{python_version.minor}.{python_version.micro}")

    if python_version < (3, 7):
        print("❌ Требуется Python 3.7 или выше!")
        return False

    # Запуск тестов
    tests = [
        ("Зависимости", test_dependencies),
        ("Модули библиотеки", test_modules),
        ("Базовый функционал", test_basic_functionality),
    ]

    results = []

    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Критическая ошибка в тесте '{test_name}': {str(e)}")
            results.append((test_name, False))

    # Итоги
    print("\n" + "="*60)
    print("ИТОГИ")
    print("="*60)

    all_passed = all(result for _, result in results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    print("\n" + "="*60)

    if all_passed:
        print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
        print("\nБиблиотека готова к использованию.")
        print("Запустите: python3 examples/01_complete_calibration_example.py")
    else:
        print("❌ НЕКОТОРЫЕ ТЕСТЫ НЕ ПРОЙДЕНЫ")
        print("\nПроверьте:")
        print("  1. pip3 install -r requirements.txt")
        print("  2. Вы находитесь в директории /Users/Admin/Desktop/SVL")
        print("  3. Все __init__.py файлы на месте")

    print("="*60 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
