"""Строит X(π) и находит минимум x₂(π) для A₁ и A₂."""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reachability import Reachability, ball, finite_set, nearest_point


ZERO = np.zeros((2, 2))
ROTATION = np.array([[0, 1], [-1, 0]], dtype=float)
INITIAL = finite_set([[1, 0]])
UNIT_DISK = ball([0, 0], 1)
COST = np.array([0, 1])
T = np.pi

# Замыкает контур для построения графика, добавляя первую вершину в конец.
def closed(vertices):
    """Замыкает контур (v₀, …, vₙ₋₁), добавляя в конец вершину v₀."""
    return np.vstack((vertices, vertices[0]))

# Задаёт заголовок, подписи осей, единый масштаб и сетку для подграфика.
def setup_axes(ax, title):
    """Задаёт оси x₁ и x₂ с единым масштабом, при котором единичные отрезки равны."""
    ax.set(title=title, xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal")
    ax.grid(color="#e2e8ef", linewidth=0.65)
    ax.set_axisbelow(True)

# Рисует внутреннее и внешнее приближения множества достижимости.
def bounds_plot(ax, inner, outer):
    """Рисует границы многоугольников, для которых P⁻ ⊆ X(t) ⊆ P⁺."""
    outer_x1, outer_x2 = closed(outer).T
    inner_x1, inner_x2 = closed(inner).T
    ax.fill(outer_x1, outer_x2, color="#eaeaf6", alpha=0.8, zorder=1)
    ax.plot(outer_x1, outer_x2, "--", color="#6e53a3", lw=1.6,
            label=r"$P^{+}$", zorder=2)
    ax.fill(inner_x1, inner_x2, color="#d9eef0", alpha=0.82, zorder=3)
    ax.plot(inner_x1, inner_x2, color="#167687", lw=1.6, label=r"$P^{-}$", zorder=4)

# Рисует траекторию и отмечает её начальную и конечную точки.
def trajectory_plot(ax, trajectory, endpoint):
    """Рисует линию (x₁(s), x₂(s)) и отмечает начальную точку x₀ и конечную точку x*(T)."""
    x1, x2 = trajectory.T
    ax.plot(x1, x2, color="#ab5028", lw=2, label=r"$x^{*}(s)$", zorder=7)
    ax.scatter(x1[0], x2[0], facecolors="white", edgecolors="#ab5028",
               linewidths=1.3, label=r"$x_0$", zorder=8)
    ax.scatter(endpoint[0], endpoint[1], color="#ab5028", marker="*",
               s=105,
               label=r"$x^{*}(t_1)$", zorder=9)

# Решает оба варианта задания, проверяет результаты и сохраняет график.
def homework(output):
    """Для A₁ и A₂ строит P⁻ и P⁺ и проверяет min x₂(T) = −T при T = π."""
    time_steps = 512
    direction_count = 12
    angles = np.linspace(0, 2 * np.pi, 721)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.65))
    for ax, A, zero_dynamics in zip(axes, (ZERO, ROTATION), (True, False)):
        setup_axes(ax, r"$A_1=0$" if zero_dynamics else r"$A_2$ (вращение)")
        reach = Reachability(A, INITIAL, UNIT_DISK, 0, T, steps=time_steps)
        inner, outer = reach.polygons(directions=direction_count)
        bounds_plot(ax, inner, outer)

        # Центр при u = 0: (1, 0) для A₁ и (cos π, −sin π) = (−1, 0) для A₂.
        lower_cost, feasible_cost, endpoint, start, controls = reach.minimize_linear(COST)
        center = reach.F_total @ start
        expected_center = [1, 0] if zero_dynamics else [-1, 0]
        np.testing.assert_allclose(center, expected_center, rtol=0, atol=1e-12)
        # Проверка формулы (5) на с. 90 для единичных p. Опора круга равна p · center + T.
        angles_check = 2 * np.pi * np.arange(direction_count) / direction_count
        normals = np.column_stack((np.cos(angles_check), np.sin(angles_check)))
        exact_support = normals @ center + T
        inner_support = (normals @ inner.T).max(axis=1)
        outer_support = (normals @ outer.T).max(axis=1)
        assert np.all(inner_support <= exact_support + 1e-11)
        assert np.all(exact_support <= outer_support + 1e-11)
        np.testing.assert_allclose(outer_support, inner_support + reach.error,
                                   rtol=0, atol=1e-11)
        # Точная граница ∂X(T) = center + T (cos α, sin α).
        circle_x1, circle_x2 = (center + T * circle).T
        ax.plot(circle_x1, circle_x2, color="#243349", lw=1.3,
                label=r"$\partial X(\pi)$", zorder=5)

        for time, label_pos, label in [
            (T / 4, (1.45, 0.46) if zero_dynamics else (0.27, -0.58), r"$t=\pi/4$"),
            (T / 2, (2.12, 0.96) if zero_dynamics else (-0.17, 0.25), r"$t=\pi/2$"),
        ]:
            snapshot = Reachability(A, INITIAL, UNIT_DISK, 0, time, steps=128)
            snapshot_inner, _ = snapshot.polygons(directions=48)
            snapshot_x1, snapshot_x2 = closed(snapshot_inner).T
            ax.plot(snapshot_x1, snapshot_x2, color="#527180", lw=0.9, alpha=0.7, zorder=5)
            ax.text(*label_pos, label, fontsize=9, color="#395261", zorder=6)

        numerical_trajectory = reach.trajectory(start, controls)

        # Нижняя точка круга: x*(T) = center + (0, −T), J* = c · x*(T).
        exact_endpoint = center + np.array([0.0, -T])
        exact_cost = COST @ exact_endpoint
        plotted_trajectory = numerical_trajectory
        if not zero_dynamics:
            # Аналитическая траектория A₂ для сравнения с дискретным решением.
            s = reach.times
            x1 = np.cos(s) + s * np.sin(s)
            x2 = -np.sin(s) + s * np.cos(s)
            plotted_trajectory = np.column_stack((x1, x2))
        trajectory_plot(ax, plotted_trajectory, exact_endpoint)
        np.testing.assert_allclose(numerical_trajectory[-1], endpoint, atol=1e-11)
        # Для A₂ радиус на сетке равен r_m = 2m sin(T/(2m)), для A₁ он равен T.
        radius_m = T if zero_dynamics else 2 * time_steps * np.sin(T / (2 * time_steps))
        np.testing.assert_allclose(endpoint, center + [0, -radius_m], rtol=0, atol=1e-11)
        np.testing.assert_allclose(inner_support, normals @ center + radius_m,
                                   rtol=0, atol=1e-11)
        assert lower_cost - 1e-12 <= exact_cost <= feasible_cost + 1e-12

        name = "A1" if zero_dynamics else "A2"
        print(f"{name}, m={time_steps}: J ∈ [{lower_cost:.10f}, {feasible_cost:.10f}], "
              f"x_h={endpoint}")
        if not zero_dynamics:
            print(f"{'m':>4}    {'Нижняя оценка':>13}    {'Допустимое J':>13}    {'Погрешность':>11}")
            for m in (32, 128, 512):
                model = reach if m == time_steps else Reachability(A, INITIAL, UNIT_DISK, 0, T, steps=m)
                lower, feasible, *_ = model.minimize_linear(COST)
                cost_error = feasible - exact_cost
                print(f"{m:4}    {lower: .10f}    {feasible: .10f}    {cost_error:.3e}")
            print("  N    Внутренняя и внешняя угловые погрешности при m → ∞")
            for n in (12, 24, 48, 96):
                half_angle = np.pi / n
                inner_error = T * (1 - np.cos(half_angle))
                outer_error = T * (1 / np.cos(half_angle) - 1)
                print(f"{n:4}    {inner_error:.6f}    {outer_error:.6f}")

        ax.set_ylim(-3.55, 3.55)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=6, frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout(rect=(0.015, 0.11, 0.985, 0.99))
    fig.savefig(output / "homework.png", dpi=210)
    plt.close(fig)


# Сравнивает приближения при одинаковом шаге по времени.
def compare_directions(output):
    """Строит P⁻ и P⁺ для четырёх угловых сеток и измеряет расстояние между ними.

    Для каждой вершины v внешнего многоугольника ищем ближайшую точку w
    внутреннего. Расстояние Хаусдорфа δ равно максимуму длин v − w.
    """
    steps = 512
    counts = (4, 8, 12, 48)
    angles = np.linspace(0, 2 * np.pi, 721)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    ink = "#182f48"
    muted = "#475f75"
    fig, axes = plt.subplots(2, len(counts), figsize=(12, 8))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.14, top=0.806,
                        wspace=0.09, hspace=0.30)
    fig.text(0.03, 0.946, "Как число направлений влияет на точность",
             fontsize=19, weight="bold", color=ink)
    fig.text(0.97, 0.946, "T = π     ·     m = 512", ha="right", fontsize=13, color=muted)

    # Начальное множество состоит из одной точки (1, 0) при любом направлении.
    start = INITIAL.argmax(np.zeros(2))
    for row, (A, name) in enumerate(((ZERO, "A₁"), (ROTATION, "A₂"))):
        reach = Reachability(A, INITIAL, UNIT_DISK, 0, T, steps=steps)
        center = reach.F_total @ start
        for col, n in enumerate(counts):
            ax = axes[row, col]
            inner, outer = reach.polygons(directions=n)
            gap = max(np.linalg.norm(v - nearest_point(inner, v)) for v in outer)
            # Один масштаб для всех панелей. Центр окна совпадает с центром круга.
            ax.set_aspect("equal")
            ax.set_xlim(center[0] - 3.42, center[0] + 3.42)
            ax.set_ylim(-3.42, 3.42)
            ax.set_axis_off()
            bounds_plot(ax, inner, outer)
            ax.plot(*(center + T * circle).T, color=ink, lw=1.0, zorder=5)
            ax.scatter(*inner.T, s=15 if n <= 12 else 5, color="#167687", zorder=6)
            ax.scatter(*center, s=14, color=ink, zorder=6)
            ax.annotate(f"({center[0]:.0f}, 0)", center, xytext=(0, -16),
                        textcoords="offset points", ha="center", color=muted, fontsize=10)
            if row == 0:
                ax.set_title(f"N = {n}    ·    {360 / n:g}°".replace(".", ","),
                             color=ink, fontsize=13, weight="bold", pad=10)
            if col == 0:
                ax.text(-0.19, 0.5, name, transform=ax.transAxes, color=ink,
                        fontsize=19, weight="bold", ha="center", va="center")
            ax.text(0.5, -0.065, f"δ = {gap:.6f}".replace(".", ","),
                    transform=ax.transAxes, ha="center", fontsize=12, color=muted)

    lines = axes[0, 0].get_lines()
    fig.legend(lines, ["Внешняя оценка P⁺", "Внутренняя оценка P⁻", "Точная граница X(π)"],
               loc="lower center", bbox_to_anchor=(0.52, 0.018), ncols=3,
               frameon=False, fontsize=12, labelcolor=ink)
    fig.savefig(output / "directions.png", dpi=180)
    plt.close(fig)


# Читает параметры запуска и настраивает график для обоих вариантов задания.
def main():
    """Вычисляет X(π) и J* для A₁ и A₂ и сохраняет общий рисунок."""
    # В кодировке CP1251 нельзя вывести знаки ∈, → и ∞ в таблицах.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="Каталог для сохранения рисунков")
    parser.add_argument("--compare", action="store_true",
                        help="Дополнительно сохранить сравнение угловых сеток в directions.png")
    args = parser.parse_args()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    homework(output)
    if args.compare:
        compare_directions(output)


if __name__ == "__main__":
    main()
