# 🎯 НАЧНИТЕ ЗДЕСЬ - SLV Calibration Library

## ⚡ ПРАВИЛЬНЫЙ способ установки на macOS (4 команды)

```bash
# 1. Перейти в директорию проекта
cd /Users/Admin/Desktop/SVL

# 2. Создать виртуальное окружение
python3 -m venv venv

# 3. Активировать виртуальное окружение
source venv/bin/activate

# 4. Установить зависимости
pip install -r requirements.txt

# 5. Проверить установку
python test_installation.py
```

Если видите `✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ!` - всё работает!

---

## ⚠️ ВАЖНО для macOS пользователей

Python на macOS (установленный через Homebrew) защищен от системных установок пакетов.

**НЕ ИСПОЛЬЗУЙТЕ:**
- ❌ `pip3 install -r requirements.txt` (даст ошибку)
- ❌ `--break-system-packages` (может сломать систему)

**ПРАВИЛЬНО:**
- ✅ Создать виртуальное окружение (venv)
- ✅ Активировать его
- ✅ Установить пакеты внутри venv

---

## 📁 Что удалено (лишние файлы)

✅ Удалены дубликаты:
- `slv_calibration.py` (в корне проекта) - старая версия
- `slv_simple_example.py` (в корне проекта) - старая версия

✅ Проект очищен, осталось только необходимое.

---

## 🚀 Пошаговая инструкция

### Шаг 1: Создание и активация venv

```bash
cd /Users/Admin/Desktop/SVL

# Создать виртуальное окружение (делается один раз)
python3 -m venv venv

# Активировать (делается каждый раз при открытии терминала)
source venv/bin/activate

# Вы увидите (venv) перед промптом:
# (venv) Admin@ShaitanMachine-Pro SVL %
```

### Шаг 2: Установка зависимостей

```bash
# Внутри активированного venv
pip install -r requirements.txt

# Установка займет ~30 секунд
```

### Шаг 3: Проверка работы

```bash
# Тест установки (5 секунд)
python test_installation.py

# Должны увидеть:
# ✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ!
```

### Шаг 4: Запуск примеров

```bash
# Быстрый тест SABR модели
python -c "
from src.models.sv_models import SABRModel, SABRParams
sabr = SABRModel(SABRParams(0.2, 0.5, -0.3, 0.4), F0=1.0)
print(f'SABR ATM IV = {sabr.implied_volatility(1.0, 1.0):.4f}')
"

# FX Data Loader
python -c "
from src.data.market_data_loader import FXDataLoader
data = FXDataLoader.load_eurusd_march_2015()
print(f'EUR/USD Spot = {data.spot:.4f}')
"

# Полный пример (30-60 секунд)
python examples/01_complete_calibration_example.py
```

---

## 🔄 Как работать с venv (ежедневно)

### При КАЖДОМ запуске терминала:

```bash
# 1. Перейти в проект
cd /Users/Admin/Desktop/SVL

# 2. Активировать venv
source venv/bin/activate

# 3. Теперь можно запускать скрипты
python test_installation.py
```

### Когда закончили работу:

```bash
# Деактивировать venv
deactivate
```

---

## 📖 Структура проекта

```
SVL/
│
├── venv/                         ← Виртуальное окружение (СОЗДАСТСЯ)
│
├── 📘 START_HERE.md              ← ВЫ ЗДЕСЬ
├── 📘 QUICKSTART.md              ← Детальный гайд
├── 📘 README.md                  ← Полная документация
│
├── 🧪 test_installation.py      ← Тест установки
│
├── 📦 src/                       ← Основной код (3,338 строк)
│   ├── calibration/
│   ├── solvers/
│   ├── pricing/
│   ├── models/
│   ├── data/
│   └── utils/
│
├── 💡 examples/
│   └── 01_complete_calibration_example.py
│
├── requirements.txt
└── setup.py
```

---

## 🎓 Что можно делать

### 1. Калибровка Хестона к FX опционам

```python
# Сохраните как test_heston.py
from src.data.market_data_loader import FXDataLoader, HestonCalibrator

data = FXDataLoader.load_eurusd_march_2015()
calibrator = HestonCalibrator(data)
params = calibrator.calibrate_to_ivs()

print(f"κ = {params['kappa']:.4f}")
print(f"θ = {params['theta']:.4f}")
print(f"ξ = {params['xi']:.4f}")
print(f"ρ = {params['rho']:.4f}")
```

Запуск:
```bash
python test_heston.py
```

### 2. Monte Carlo симуляция

```python
# Сохраните как test_mc.py
import numpy as np
from src.solvers.monte_carlo_solver import MonteCarloSLVSolver, MonteCarloParams

mc_params = MonteCarloParams(n_particles=5000, n_time_steps=50, seed=42)

solver = MonteCarloSLVSolver(
    lambda t, S: 1.0,
    r=0.01, d=0.005,
    kappa=2.0, m=0.04, xi=0.25, rho=-0.5,
    params=mc_params
)

S_paths, V_paths = solver.simulate_paths(S0=1.0, V0=0.04, T=1.0)
print(f"E[S_T] = {np.mean(S_paths[-1, :]):.4f}")
```

Запуск:
```bash
python test_mc.py
```

### 3. SABR калибровка

```python
# Сохраните как test_sabr.py
import numpy as np
from src.models.sv_models import SABRModel, SABRParams

strikes = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
market_ivs = np.array([0.22, 0.20, 0.19, 0.20, 0.23])

sabr = SABRModel(SABRParams(alpha=0.2, beta=0.5, rho=-0.3, nu=0.4), F0=1.0)
calibrated = sabr.calibrate_to_smile(strikes, market_ivs, T=1.0, beta=0.5)

print(f"α = {calibrated.alpha:.4f}")
print(f"ρ = {calibrated.rho:.4f}")
print(f"ν = {calibrated.nu:.4f}")
```

Запуск:
```bash
python test_sabr.py
```

---

## 🔧 Решение проблем

### Проблема: "externally-managed-environment"

**Причина:** macOS защищает системный Python

**Решение:**
```bash
# Используйте venv (правильно)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Проблема: venv не активируется

**Проверка:**
```bash
# Убедитесь что файл существует
ls -la venv/bin/activate

# Попробуйте полный путь
source /Users/Admin/Desktop/SVL/venv/bin/activate
```

### Проблема: "No module named 'src'"

**Решение:**
```bash
# Убедитесь что venv активирован
source venv/bin/activate

# Убедитесь что вы в правильной директории
pwd
# Должно показать: /Users/Admin/Desktop/SVL
```

### Проблема: Медленная работа

**Оптимизация:**
```bash
# Установите Numba для ускорения
pip install numba

# Или уменьшите n_particles в примерах
# n_particles=10000 → 1000
```

---

## 📊 Производительность

| Операция                    | Время     |
|-----------------------------|-----------|
| Установка venv              | 5 сек     |
| Установка зависимостей      | 30 сек    |
| Тест установки              | < 1 сек   |
| Калибровка Хестона          | 1-2 сек   |
| MC симуляция (5k путей)     | 2-3 сек   |
| Полный пример               | 30-60 сек |

---

## ✅ Чек-лист для начала

- [ ] Создано venv (`python3 -m venv venv`)
- [ ] Активировано venv (`source venv/bin/activate`)
- [ ] Установлены зависимости (`pip install -r requirements.txt`)
- [ ] Тест пройден (`python test_installation.py`)
- [ ] Запущен простой пример
- [ ] Запущен полный пример

---

## 🎯 Следующие шаги

### Новичкам:
1. ✅ Создайте venv
2. ✅ Запустите тест
3. 📖 Изучите примеры в `QUICKSTART.md`
4. 🚀 Запустите полный пример

### Продвинутым:
1. 📚 Читайте `README.md`
2. 🔬 Воспроизводите результаты из статьи
3. 🛠 Экспериментируйте с параметрами

---

## 💡 Полезные команды

```bash
# Создать venv (один раз)
python3 -m venv venv

# Активировать venv (каждый раз)
source venv/bin/activate

# Обновить pip
pip install --upgrade pip

# Установить зависимости
pip install -r requirements.txt

# Деактивировать venv
deactivate

# Удалить venv (если нужно переустановить)
rm -rf venv
```

---

## 📚 Документация

- `QUICKSTART.md` - Детальный гайд с примерами
- `README.md` - Полная API документация
- `IMPROVEMENTS_PLAN.md` - План развития
- Каждый модуль содержит встроенные примеры

---

**Готово! С venv всё работает идеально! 🚀**

*Библиотека реализует методы из статьи "The calibration of stochastic local-volatility models"*

*Версия: 0.1.0 | macOS Compatible | MIT License*
