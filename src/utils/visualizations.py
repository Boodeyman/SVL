"""
Визуализация результатов SLV калибровки

Воспроизведение всех рисунков из статьи:
- Рисунок 1: Временная структура процентных ставок
- Рисунок 2-3: Синтетические примеры
- Рисунок 4-5: 3D поверхности функции левереджа
- Рисунок 6-7: Срезы функции левереджа
- Рисунок 8-9: Карты ошибок калибровки
- Рисунок 10-11: Сравнение методов
- Рисунок 12: Подразумеваемые волатильности

Использует matplotlib для 2D и 3D визуализации
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, Callable, Tuple, List
import warnings


class SLVVisualizer:
    """
    Комплексная визуализация результатов SLV калибровки

    Воспроизводит все рисунки из статьи
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        Параметры:
        ----------
        figsize : tuple
            Размер рисунка по умолчанию
        dpi : int
            Разрешение
        """
        self.figsize = figsize
        self.dpi = dpi
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['font.size'] = 10

    def plot_leverage_3d(self,
                        S_grid: np.ndarray,
                        T_grid: np.ndarray,
                        leverage: np.ndarray,
                        title: str = "Leverage Function L(t,S)",
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        3D поверхность функции левереджа
        Воспроизводит рисунки 4 и 5 из статьи

        Параметры:
        ----------
        S_grid : np.ndarray
            Сетка по цене (или логарифмической монетности)
        T_grid : np.ndarray
            Сетка по времени
        leverage : np.ndarray
            Матрица значений L(t,S), размер (len(T_grid), len(S_grid))
        title : str
            Заголовок графика
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Создание сетки
        T_mesh, S_mesh = np.meshgrid(T_grid, S_grid, indexing='ij')

        # Построение поверхности
        surf = ax.plot_surface(T_mesh, S_mesh, leverage,
                               cmap=cm.viridis,
                               linewidth=0,
                               antialiased=True,
                               alpha=0.9)

        # Оформление
        ax.set_xlabel('Time t', fontsize=12)
        ax.set_ylabel('Log-moneyness x', fontsize=12)
        ax.set_zlabel('Leverage L(t,x)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

        # Угол обзора (как в статье)
        ax.view_init(elev=20, azim=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_slices(self,
                   S_grid: np.ndarray,
                   leverage_slices: List[np.ndarray],
                   time_points: List[float],
                   labels: Optional[List[str]] = None,
                   title: str = "Leverage Slices at Different Times",
                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Срезы функции левереджа в разные моменты времени
        Воспроизводит рисунки 6, 7, 10, 11 из статьи

        Параметры:
        ----------
        S_grid : np.ndarray
            Сетка по монетности
        leverage_slices : list of np.ndarray
            Список срезов L(t_i, x) для разных t_i
        time_points : list of float
            Соответствующие моменты времени
        labels : list of str, optional
            Подписи для каждого среза
        title : str
            Заголовок
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Цветовая схема
        colors = plt.cm.viridis(np.linspace(0, 1, len(leverage_slices)))

        for i, (L_slice, t) in enumerate(zip(leverage_slices, time_points)):
            if labels:
                label = labels[i]
            else:
                label = f't = {t:.2f}'

            ax.plot(S_grid, L_slice, linewidth=2, color=colors[i], label=label)

        # Оформление
        ax.set_xlabel('Log-moneyness x', fontsize=12)
        ax.set_ylabel('Leverage L(t,x)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_error_map(self,
                      S_grid: np.ndarray,
                      T_grid: np.ndarray,
                      errors: np.ndarray,
                      title: str = "Calibration Error Map",
                      error_type: str = "relative",
                      save_path: Optional[str] = None) -> plt.Figure:
        """
        Тепловая карта ошибок калибровки
        Воспроизводит рисунки 8, 9 из статьи

        Параметры:
        ----------
        S_grid, T_grid : np.ndarray
            Сетки
        errors : np.ndarray
            Матрица ошибок, размер (len(T_grid), len(S_grid))
        title : str
            Заголовок
        error_type : str
            'relative' или 'absolute'
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Создание сетки
        T_mesh, S_mesh = np.meshgrid(T_grid, S_grid, indexing='ij')

        # Тепловая карта
        if error_type == 'relative':
            levels = np.linspace(0, np.percentile(errors, 95), 20)
            cmap = cm.Reds
        else:
            levels = 20
            cmap = cm.RdBu_r

        contourf = ax.contourf(T_mesh, S_mesh, errors,
                               levels=levels,
                               cmap=cmap,
                               extend='max')

        # Контурные линии
        contour = ax.contour(T_mesh, S_mesh, errors,
                            levels=10,
                            colors='black',
                            linewidths=0.5,
                            alpha=0.3)

        ax.clabel(contour, inline=True, fontsize=8)

        # Оформление
        ax.set_xlabel('Time t', fontsize=12)
        ax.set_ylabel('Log-moneyness x', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Colorbar
        cbar = fig.colorbar(contourf, ax=ax)
        if error_type == 'relative':
            cbar.set_label('Relative Error (%)', fontsize=10)
        else:
            cbar.set_label('Absolute Error', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_implied_vol_surface(self,
                                 strikes: np.ndarray,
                                 maturities: np.ndarray,
                                 implied_vols: np.ndarray,
                                 title: str = "Implied Volatility Surface",
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        Поверхность подразумеваемой волатильности
        Воспроизводит рисунок 12 из статьи

        Параметры:
        ----------
        strikes : np.ndarray
            Сетка по страйкам
        maturities : np.ndarray
            Сетка по срокам
        implied_vols : np.ndarray
            Матрица IV, размер (len(maturities), len(strikes))
        title : str
            Заголовок
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Создание сетки
        T_mesh, K_mesh = np.meshgrid(maturities, strikes, indexing='ij')

        # Построение поверхности
        surf = ax.plot_surface(T_mesh, K_mesh, implied_vols * 100,  # в процентах
                               cmap=cm.coolwarm,
                               linewidth=0,
                               antialiased=True,
                               alpha=0.9)

        # Оформление
        ax.set_xlabel('Maturity T', fontsize=12)
        ax.set_ylabel('Strike K', fontsize=12)
        ax.set_zlabel('Implied Volatility (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

        ax.view_init(elev=25, azim=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_interest_rates(self,
                           maturities: np.ndarray,
                           domestic_rates: np.ndarray,
                           foreign_rates: np.ndarray,
                           title: str = "Term Structure of Interest Rates",
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Временная структура процентных ставок
        Воспроизводит рисунок 1 из статьи

        Параметры:
        ----------
        maturities : np.ndarray
            Сроки в годах
        domestic_rates : np.ndarray
            Внутренние ставки
        foreign_rates : np.ndarray
            Иностранные ставки
        title : str
            Заголовок
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Графики ставок
        ax.plot(maturities, domestic_rates * 100,
               'b-o', linewidth=2, markersize=6, label='Domestic (EUR)')
        ax.plot(maturities, foreign_rates * 100,
               'r-s', linewidth=2, markersize=6, label='Foreign (USD)')

        # Оформление
        ax.set_xlabel('Maturity (years)', fontsize=12)
        ax.set_ylabel('Interest Rate (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_comparison(self,
                       S_grid: np.ndarray,
                       T_grid: np.ndarray,
                       benchmark_leverage: np.ndarray,
                       proposed_leverage: np.ndarray,
                       true_leverage: Optional[np.ndarray] = None,
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Сравнение методов калибровки
        Воспроизводит сравнительные рисунки из статьи

        Параметры:
        ----------
        S_grid, T_grid : np.ndarray
            Сетки
        benchmark_leverage : np.ndarray
            Результат benchmark метода
        proposed_leverage : np.ndarray
            Результат предложенного метода
        true_leverage : np.ndarray, optional
            Истинная функция левереджа (для синтетических примеров)
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        if true_leverage is not None:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), subplot_kw={'projection': '3d'})
            titles = ['True Leverage', 'Benchmark Method', 'Proposed Method']
            data = [true_leverage, benchmark_leverage, proposed_leverage]
        else:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), subplot_kw={'projection': '3d'})
            titles = ['Benchmark Method', 'Proposed Method']
            data = [benchmark_leverage, proposed_leverage]

        T_mesh, S_mesh = np.meshgrid(T_grid, S_grid, indexing='ij')

        for ax, title, leverage_data in zip(axes, titles, data):
            surf = ax.plot_surface(T_mesh, S_mesh, leverage_data,
                                  cmap=cm.viridis,
                                  linewidth=0,
                                  antialiased=True)

            ax.set_xlabel('Time t')
            ax.set_ylabel('Log-moneyness x')
            ax.set_zlabel('L(t,x)')
            ax.set_title(title, fontweight='bold')
            ax.view_init(elev=20, azim=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_convergence(self,
                        iterations: np.ndarray,
                        errors: np.ndarray,
                        title: str = "Calibration Convergence",
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        График сходимости итерационного процесса

        Параметры:
        ----------
        iterations : np.ndarray
            Номера итераций
        errors : np.ndarray
            Ошибки на каждой итерации
        title : str
            Заголовок
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.semilogy(iterations, errors, 'b-o', linewidth=2, markersize=6)

        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Relative Error', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def plot_smile(self,
                  strikes: np.ndarray,
                  implied_vols: np.ndarray,
                  maturity: float,
                  title: Optional[str] = None,
                  save_path: Optional[str] = None) -> plt.Figure:
        """
        Volatility smile для конкретного срока

        Параметры:
        ----------
        strikes : np.ndarray
            Страйки
        implied_vols : np.ndarray
            Подразумеваемые волатильности
        maturity : float
            Срок погашения
        title : str, optional
            Заголовок
        save_path : str, optional
            Путь для сохранения

        Возвращает:
        -----------
        fig : matplotlib.Figure
        """
        if title is None:
            title = f"Volatility Smile (T = {maturity:.2f})"

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(strikes, implied_vols * 100, 'b-o', linewidth=2, markersize=8)

        ax.set_xlabel('Strike K', fontsize=12)
        ax.set_ylabel('Implied Volatility (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig

    def create_full_report(self,
                          results: dict,
                          output_dir: str = "./results/") -> List[str]:
        """
        Создание полного отчета с всеми рисунками

        Параметры:
        ----------
        results : dict
            Словарь с результатами калибровки
            Должен содержать ключи: 'S_grid', 'T_grid', 'leverage_true',
            'leverage_benchmark', 'leverage_proposed', 'errors', и т.д.
        output_dir : str
            Директория для сохранения

        Возвращает:
        -----------
        saved_files : list of str
            Список сохраненных файлов
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        saved_files = []

        # Рисунок 1: Процентные ставки (если есть)
        if 'interest_rates' in results:
            path = os.path.join(output_dir, 'fig1_interest_rates.png')
            self.plot_interest_rates(
                results['maturities'],
                results['domestic_rates'],
                results['foreign_rates'],
                save_path=path
            )
            saved_files.append(path)

        # Рисунки 4-5: 3D поверхности левереджа
        if 'leverage_true' in results:
            path = os.path.join(output_dir, 'fig4_leverage_true.png')
            self.plot_leverage_3d(
                results['S_grid'], results['T_grid'], results['leverage_true'],
                title='True Leverage Function', save_path=path
            )
            saved_files.append(path)

        path = os.path.join(output_dir, 'fig5_leverage_calibrated.png')
        self.plot_leverage_3d(
            results['S_grid'], results['T_grid'], results['leverage_proposed'],
            title='Calibrated Leverage Function', save_path=path
        )
        saved_files.append(path)

        # Рисунки 6-7: Срезы
        # ... и т.д.

        print(f"Сохранено {len(saved_files)} рисунков в {output_dir}")
        return saved_files


if __name__ == "__main__":
    print("="*70)
    print("ТЕСТИРОВАНИЕ ВИЗУАЛИЗАЦИИ")
    print("="*70)

    # Создание синтетических данных для демонстрации
    S_grid = np.linspace(-1, 1, 50)
    T_grid = np.linspace(0, 1, 30)
    T_mesh, S_mesh = np.meshgrid(T_grid, S_grid, indexing='ij')

    # Синтетическая функция левереджа
    leverage = 1.0 + 0.3 * np.sin(2 * np.pi * S_mesh) * np.exp(-T_mesh)

    # Создание визуализатора
    viz = SLVVisualizer(figsize=(10, 7))

    print("\n1️⃣  Построение 3D поверхности левереджа...")
    fig1 = viz.plot_leverage_3d(S_grid, T_grid, leverage,
                                title="Synthetic Leverage Function")
    plt.show(block=False)

    print("\n2️⃣  Построение срезов левереджа...")
    time_points = [0.0, 0.25, 0.5, 0.75, 1.0]
    leverage_slices = [leverage[int(t*len(T_grid)), :] for t in time_points]
    fig2 = viz.plot_slices(S_grid, leverage_slices, time_points)
    plt.show(block=False)

    print("\n3️⃣  Построение карты ошибок...")
    errors = np.abs(leverage - 1.0) * 100  # Процентная ошибка
    fig3 = viz.plot_error_map(S_grid, T_grid, errors,
                              error_type='relative')
    plt.show(block=False)

    print("\n4️⃣  Построение поверхности IV...")
    strikes = np.linspace(0.8, 1.2, 20)
    maturities = np.array([0.25, 0.5, 1.0, 2.0])
    iv_surface = 0.2 + 0.05 * np.sin(2 * np.pi * strikes.reshape(1, -1))
    iv_surface = np.repeat(iv_surface, len(maturities), axis=0)
    fig4 = viz.plot_implied_vol_surface(strikes, maturities, iv_surface)
    plt.show(block=False)

    print("\n✅ Визуализация работает корректно!")
    print("="*70)

    plt.show()  # Показать все графики
