# 🚀 Быстрый старт - SLV Calibration Library

## Шаг 1: Проверка установки Python

```bash
# Убедитесь, что Python 3.7+ установлен
python3 --version
# Должно показать: Python 3.7.x или выше
```

## Шаг 2: Установка зависимостей

```bash
# Переход в директорию проекта
cd /Users/Admin/Desktop/SVL

# Установка зависимостей
pip3 install -r requirements.txt

# Или установка в development режиме
pip3 install -e .
```

## Шаг 3: Проверка работоспособности

### 3.1 Быстрый тест (5 секунд)

```bash
python3 test_installation.py
```

Должен вывести:
```
✓ NumPy работает
✓ SciPy работает
✓ Matplotlib работает
✓ Все модули импортируются корректно
✅ Установка успешна!
```

### 3.2 Тестирование отдельных модулей

```bash
# ADI Solver
python3 src/solvers/adi_solver.py

# Local Volatility Calibrator
python3 src/calibration/local_volatility_calibrator.py

# Monte Carlo Solver
python3 src/solvers/monte_carlo_solver.py

# Экзотические опционы
python3 src/pricing/exotic_options.py

# Market Data Loader
python3 src/data/market_data_loader.py

# Альтернативные SV модели
python3 src/models/sv_models.py

# Визуализация
python3 src/utils/visualizations.py
```

## Шаг 4: Запуск полного примера

```bash
# Полный пример калибровки (занимает ~30-60 секунд)
python3 examples/01_complete_calibration_example.py
```

Этот скрипт:
1. Загрузит EUR/USD данные
2. Откалибрует параметры Хестона
3. Построит локальную волатильность
4. Запустит Monte Carlo симуляцию
5. Оценит барьерные и азиатские опционы
6. Создаст 3 графика (сохранятся как .png файлы)

## Шаг 5: Примеры использования

### Пример 1: Калибровка Хестона к FX данным

```python
from src.data.market_data_loader import FXDataLoader, HestonCalibrator

# Загрузка данных
data = FXDataLoader.load_eurusd_march_2015()

# Калибровка
calibrator = HestonCalibrator(data)
params = calibrator.calibrate_to_ivs()

print(f"κ = {params['kappa']:.4f}")
print(f"θ = {params['theta']:.4f}")
print(f"ξ = {params['xi']:.4f}")
print(f"ρ = {params['rho']:.4f}")
```

Сохраните как `my_test.py` и запустите:
```bash
python3 my_test.py
```

### Пример 2: Monte Carlo симуляция

```python
import numpy as np
from src.solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

# Функция левереджа
def leverage(t, S):
    return 1.0

# Параметры
mc_params = MonteCarloParams(n_particles=5000, n_time_steps=50, seed=42)

# Решатель
solver = MonteCarloSLVSolver(
    leverage, r=0.01, d=0.005,
    kappa=2.0, m=0.04, xi=0.25, rho=-0.5,
    params=mc_params
)

# Симуляция
S_paths, V_paths = solver.simulate_paths(S0=1.0, V0=0.04, T=1.0)

print(f"E[S_T] = {np.mean(S_paths[-1, :]):.4f}")
```

### Пример 3: SABR калибровка

```python
import numpy as np
from src.models.sv_models import SABRModel, SABRParams

# Рыночные данные (синтетические)
strikes = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
market_ivs = np.array([0.22, 0.20, 0.19, 0.20, 0.23])

# SABR модель
sabr = SABRModel(SABRParams(alpha=0.2, beta=0.5, rho=-0.3, nu=0.4), F0=1.0)

# Калибровка
calibrated = sabr.calibrate_to_smile(strikes, market_ivs, T=1.0, beta=0.5)

print(f"α = {calibrated.alpha:.4f}")
print(f"ρ = {calibrated.rho:.4f}")
print(f"ν = {calibrated.nu:.4f}")
```

### Пример 4: Барьерный опцион

```python
import numpy as np
from src.pricing.exotic_options import BarrierOption, BarrierOptionParams

# Параметры опциона
params = BarrierOptionParams(
    barrier_type='down-and-out',
    barrier_level=0.85,
    strike=1.0,
    maturity=1.0,
    option_type='call'
)

# Сетки
S_grid = np.linspace(0.5, 1.5, 100)
V_grid = np.linspace(0, 0.15, 80)

# Функция левереджа
leverage = lambda t, S: 1.0

# Ценообразование
pricer = BarrierOption(S_grid, V_grid, dt=0.01, r=0.01, d=0.005)
price, std_err = pricer.price_monte_carlo(
    params, leverage,
    kappa=2.0, m=0.04, xi=0.25, rho=-0.5,
    S0=1.0, V0=0.04, n_simulations=5000
)

print(f"Цена: {price:.6f} ± {std_err:.6f}")
```

## Шаг 6: Интерактивная работа (опционально)

### Python REPL

```bash
python3
```

```python
>>> from src.data.market_data_loader import FXDataLoader
>>> data = FXDataLoader.load_eurusd_march_2015()
>>> data.spot
1.0558
```

### IPython (если установлен)

```bash
pip3 install ipython
ipython
```

```python
In [1]: from src.models.sv_models import SABRModel, SABRParams
In [2]: sabr = SABRModel(SABRParams(0.2, 0.5, -0.3, 0.4), F0=1.0)
In [3]: sabr.implied_volatility(1.0, 1.0)
Out[3]: 0.2134...
```

## Решение проблем

### Ошибка: "ModuleNotFoundError: No module named 'numpy'"

```bash
pip3 install numpy scipy matplotlib pandas
```

### Ошибка: "ModuleNotFoundError: No module named 'src'"

```bash
# Убедитесь, что вы в правильной директории
cd /Users/Admin/Desktop/SVL

# Или добавьте путь
export PYTHONPATH="${PYTHONPATH}:/Users/Admin/Desktop/SVL"
```

### Ошибка: "ImportError: cannot import name 'ADISolver'"

```bash
# Проверьте структуру
ls -la src/solvers/

# Должны быть:
# - __init__.py
# - adi_solver.py
# - monte_carlo_solver.py
```

### Графики не отображаются

```bash
# Установите backend для matplotlib
pip3 install PyQt5
```

Или добавьте в начало скрипта:
```python
import matplotlib
matplotlib.use('Agg')  # Сохранение без отображения
```

## Производительность

**Типичное время выполнения на обычном ноутбуке:**

- Тест установки: **< 1 сек**
- Калибровка Хестона: **1-2 сек**
- Local Vol калибровка: **10-30 сек**
- MC симуляция (10k путей): **2-5 сек**
- Барьерный опцион (5k MC): **3-7 сек**
- Полный пример: **30-60 сек**

## Следующие шаги

1. Изучите `README.md` для полной документации
2. Посмотрите `examples/01_complete_calibration_example.py`
3. Прочитайте `IMPROVEMENTS_PLAN.md` для будущих возможностей
4. Запустите тесты отдельных модулей

## Полезные команды

```bash
# Просмотр структуры проекта
tree -L 3 -I '__pycache__'

# Подсчет строк кода
find src -name "*.py" -exec wc -l {} + | tail -1

# Создание виртуального окружения (рекомендуется)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Деактивация виртуального окружения
deactivate
```

## Документация

- `README.md` - Полная документация
- `IMPROVEMENTS_PLAN.md` - План развития
- `IMPLEMENTATION_SUMMARY.md` - Отчет о реализации
- Каждый модуль содержит docstrings с примерами

---

**Готово! Проект готов к использованию.** 🎉

Если возникнут вопросы, проверьте секцию "Решение проблем" выше.
