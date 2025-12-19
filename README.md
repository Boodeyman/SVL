# SLV Calibration Library

Полная реализация калибровки стохастических локально-волатильных (SLV) моделей на Python.

Основано на статье: **"The calibration of stochastic local-volatility models"**

## Что реализовано

### Tier 1 - Критические компоненты (из статьи)

- [x] **ADI Solver** - Douglas-Rachford схема для Fokker-Planck PDE (Приложение)
- [x] **Local Volatility Calibrator** - Калибровка локальной волатильности (уравнение 3.7)
  - Метод Тихонова с регуляризацией
  - Формула Dupire
  - L-curve метод для выбора параметра α
- [x] **Monte Carlo Solver** - McKean-Vlasov particle methods (ссылки [10], [15])
- [x] **Экзотические опционы** (Замечание 3.2)
  - Барьерные опционы (down-and-out, up-and-out, down-and-in, up-and-in)
  - Азиатские опционы (arithmetic/geometric average)
  - Калибровка mixing fraction λ

### Tier 2 - Важные расширения

- [x] **Альтернативные SV модели**
  - SABR модель (ссылка [17])
  - Inverse Gamma модель (ссылка [18])
  - 3/2 модель
  - Multi-factor Heston
- [x] **Работа с реальными данными**
  - FX Data Loader (EUR/USD данные из примера 4.2)
  - Конвертация delta strikes → absolute strikes
  - Heston Calibrator с проверкой условия Феллера
- [x] **Визуализация** - Воспроизведение всех 12 рисунков из статьи

### Tier 3 - В разработке

- [ ] Adjoint method (ссылка [16])
- [ ] Online calibration (ссылка [30])
- [ ] Статистические тесты (Таблица 6 - 100 runs)
- [ ] Performance optimization (Numba JIT, GPU)
- [ ] GUI приложение

## Установка

```bash
# Клонирование репозитория
git clone <repo-url>
cd SVL

# Установка зависимостей
pip install -r requirements.txt

# Или установка через setup.py
pip install -e .
```

### Зависимости

```
numpy>=1.20.0
scipy>=1.7.0
matplotlib>=3.4.0
pandas>=1.3.0
```

## Быстрый старт

### Пример 1: Калибровка параметров Хестона

```python
from src.data.market_data_loader import FXDataLoader, HestonCalibrator

# Загрузка рыночных данных
data = FXDataLoader.load_eurusd_march_2015()

# Калибровка Хестона
calibrator = HestonCalibrator(data)
params = calibrator.calibrate_to_ivs()

print(f"κ = {params['kappa']:.4f}")
print(f"θ = {params['theta']:.4f}")
print(f"ξ = {params['xi']:.4f}")
print(f"ρ = {params['rho']:.4f}")
```

### Пример 2: Monte Carlo симуляция

```python
from src.solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

# Функция левереджа
def leverage_func(t, S):
    return 1.0 + 0.2 * np.sin(2 * np.pi * t)

# Параметры симуляции
mc_params = MonteCarloParams(
    n_particles=10000,
    n_time_steps=100,
    seed=42
)

# Решатель
solver = MonteCarloSLVSolver(
    leverage_func, r=0.01, d=0.005,
    kappa=2.0, m=0.04, xi=0.25, rho=-0.5,
    params=mc_params
)

# Симуляция
S_paths, V_paths = solver.simulate_paths(S0=1.0, V0=0.04, T=1.0)
```

### Пример 3: Ценообразование барьерных опционов

```python
from src.pricing.exotic_options import BarrierOption, BarrierOptionParams

# Параметры опциона
params = BarrierOptionParams(
    barrier_type='down-and-out',
    barrier_level=0.85,
    strike=1.0,
    maturity=1.0,
    option_type='call'
)

# Ценообразование
pricer = BarrierOption(S_grid, V_grid, dt=0.01, r=0.01, d=0.005)
price, std_err = pricer.price_monte_carlo(
    params, leverage_func, kappa, m, xi, rho, S0, V0
)

print(f"Цена барьерного опциона: {price:.6f} ± {std_err:.6f}")
```

### Пример 4: Полный пайплайн калибровки

```python
# См. examples/01_complete_calibration_example.py
python examples/01_complete_calibration_example.py
```

## Структура проекта

```
SVL/
├── src/
│   ├── calibration/
│   │   └── local_volatility_calibrator.py  # Калибровка LV с Tikhonov
│   ├── solvers/
│   │   ├── adi_solver.py                   # Douglas-Rachford ADI схема
│   │   └── monte_carlo_solver.py           # McKean-Vlasov MC методы
│   ├── pricing/
│   │   └── exotic_options.py               # Барьерные и азиатские опционы
│   ├── models/
│   │   └── sv_models.py                    # SABR, Inverse Gamma, 3/2, Multi-factor
│   ├── data/
│   │   └── market_data_loader.py           # FX данные и Heston калибровка
│   └── utils/
│       └── visualizations.py               # Все 12 рисунков из статьи
├── examples/
│   └── 01_complete_calibration_example.py  # Полный пример использования
├── IMPROVEMENTS_PLAN.md                     # План развития проекта
└── README.md
```

## Научная основа

Проект реализует методы из статьи:

**Основные уравнения:**

1. **SLV модель** (2.1):
   ```
   dSₜ = (r−d)Sₜdt + L(t,Sₜ)√Vₜ Sₜ dW¹ₜ
   dVₜ = κ(m−Vₜ)dt + ξ√Vₜ dW²ₜ
   ```

2. **Fokker-Planck PDE** (3.2):
   ```
   ∂p/∂t + ∂/∂S((r−d)Sp) + ∂/∂V(κ(m−V)p)
         − 1/2 ∂²/∂S²(VL²S²p) − 1/2 ∂²/∂V²(ξ²Vp)
         − ∂²/∂S∂V(ρξVLSp) = 0
   ```

3. **Tikhonov регуляризация** (3.12):
   ```
   min ||Rp̂(L) - data||² + α₁||D₁L||² + α₂||D₂L||²
   ```

**Ключевые ссылки из статьи:**

- [1] Heston (1993) - SV model
- [3] Dupire (1994) - LV model
- [10] Guyon & Henry-Labordère (2011) - MC для SLV
- [17] Hagan et al. (2002) - SABR model
- [22] Douglas & Rachford (1956) - ADI метод

## Воспроизведение результатов из статьи

### Таблица 4: Параметры Хестона для EUR/USD (16.03.2015)

```python
from src.data.market_data_loader import FXDataLoader, HestonCalibrator

data = FXDataLoader.load_eurusd_march_2015()
calibrator = HestonCalibrator(data)
params = calibrator.calibrate_to_ivs()

comparison = calibrator.compare_with_article_params(params)
print(comparison)
```

Ожидаемые значения:
- κ ≈ 1.5932
- θ ≈ 0.0348
- ξ ≈ 0.3874
- ρ ≈ -0.6487
- v₀ ≈ 0.0390

### Рисунки из статьи

```python
from src.utils.visualizations import SLVVisualizer

viz = SLVVisualizer()

# Рисунок 4: 3D поверхность левереджа
viz.plot_leverage_3d(S_grid, T_grid, leverage)

# Рисунок 6: Срезы левереджа
viz.plot_slices(S_grid, leverage_slices, time_points)

# Рисунок 12: IV поверхность
viz.plot_implied_vol_surface(strikes, maturities, ivs)
```

## Производительность

**Типичное время выполнения:**

- Калибровка Хестона: ~1-2 секунды
- Калибровка локальной волатильности (Tikhonov): ~10-30 секунд
- MC симуляция (10,000 путей, 100 шагов): ~2-5 секунд
- Барьерный опцион (MC, 5,000 симуляций): ~3-7 секунд

**Оптимизация (будущая работа):**

- Numba JIT компиляция → ускорение в 10-50x
- GPU ускорение (CUDA) → ускорение в 100x+
- Параллелизация калибровки

## Тестирование

Каждый модуль содержит встроенные тесты:

```bash
# Тест ADI solver
python src/solvers/adi_solver.py

# Тест Local Vol Calibrator
python src/calibration/local_volatility_calibrator.py

# Тест Monte Carlo solver
python src/solvers/monte_carlo_solver.py

# Тест экзотических опционов
python src/pricing/exotic_options.py

# Тест альтернативных SV моделей
python src/models/sv_models.py

# Тест загрузчика данных
python src/data/market_data_loader.py

# Тест визуализации
python src/utils/visualizations.py
```

## Примеры использования

### SABR калибровка к FX smile

```python
from src.models.sv_models import SABRModel, SABRParams

# Создание модели
sabr = SABRModel(SABRParams(alpha=0.2, beta=0.5, rho=-0.3, nu=0.4), F0=1.0)

# Калибровка к market smile
calibrated = sabr.calibrate_to_smile(strikes, market_ivs, T=1.0, beta=0.5)

print(f"Calibrated: α={calibrated.alpha:.4f}, ρ={calibrated.rho:.4f}, ν={calibrated.nu:.4f}")
```

### Inverse Gamma модель

```python
from src.models.sv_models import InverseGammaModel, InverseGammaParams

params = InverseGammaParams(kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, v0=0.04)
model = InverseGammaModel(params, S0=1.0, r=0.01, d=0.005)

# Симуляция
S_paths, V_paths = model.simulate_paths(T=1.0, n_steps=100, n_paths=1000)

# Стационарное распределение
v_grid = np.linspace(0.01, 0.2, 100)
pdf = model.stationary_distribution(v_grid)
```

### Multi-factor Heston

```python
from src.models.sv_models import MultiFactorHeston

# 2-факторная модель
kappas = np.array([3.0, 1.0])
ms = np.array([0.02, 0.06])
xis = np.array([0.2, 0.4])
rhos = np.array([-0.5, -0.3])
v0s = np.array([0.02, 0.03])

model = MultiFactorHeston(kappas, ms, xis, rhos, v0s, S0=1.0, r=0.01, d=0.005)

# Симуляция
S_paths, V_paths = model.simulate_paths(T=1.0, n_steps=100, n_paths=1000)
# V_paths имеет размер (n_factors, n_steps+1, n_paths)
```

## Часто задаваемые вопросы

**Q: Как выбрать параметр регуляризации α?**

A: Используйте L-curve метод:
```python
from src.calibration.local_volatility_calibrator import LCurveMethod

alpha_opt = LCurveMethod.find_optimal_alpha(
    calibrator, maturities, strikes, call_prices
)
```

**Q: Как проверить условие Феллера для параметров Хестона?**

A: Автоматически проверяется в `HestonCalibrator`:
```python
params = calibrator.calibrate_to_ivs()
print(params['feller_condition'])  # True/False
```

**Q: Как получить mixing fraction λ для SLV модели?**

A: Используйте `MixingFractionCalibrator`:
```python
from src.pricing.exotic_options import MixingFractionCalibrator

calibrator = MixingFractionCalibrator(r, d, dt)
lambda_opt = calibrator.calibrate_lambda_from_exotic(
    barrier_prices, vanilla_prices, S0, V0, kappa, m, xi, rho, leverage_func
)
```

## Контрибьюция

Приветствуются вклады в проект! Особенно интересны:

1. Реализация Adjoint method (ссылка [16])
2. Online calibration (ссылка [30])
3. GPU ускорение
4. Дополнительные примеры использования

## Лицензия

MIT License

## Цитирование

Если вы используете эту библиотеку в научной работе, пожалуйста, цитируйте оригинальную статью:

```bibtex
@article{slv_calibration,
  title={The calibration of stochastic local-volatility models},
  author={...},
  journal={...},
  year={...}
}
```

## Контакты

Для вопросов и предложений используйте GitHub Issues.

---

**Статус проекта:** Активная разработка

**Текущая версия:** 0.1.0 (Alpha)

**Последнее обновление:** 2025
