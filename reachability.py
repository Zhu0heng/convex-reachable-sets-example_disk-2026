"""Как найти крайние точки множества достижимости и минимум в заданном направлении.

В задании x и y обозначают координаты точки на плоскости.
Скорость = скорость без управления + управление.
Для A1 получаем vx = ux,     vy = uy.
Для A2 получаем vx = y + ux, vy = -x + uy.

Как читать код
    a * b   умножает числа или соответствующие элементы массивов.
    p @ v   для двух векторов на плоскости даёт px * vx + py * vy.
    M @ v   умножает каждую строку матрицы M на вектор v.
    M.T     меняет строки и столбцы местами.

Для A₁ и A₂ ищем наименьшую координату y в момент t = π.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.spatial import ConvexHull


Array = NDArray[np.float64]


@dataclass(frozen=True)
class SupportSet:
    """Хранит размерность, верхнюю границу длины вектора и способ выбора точки.

    Оценка точки = qx * x + qy * y. Метод argmax выбирает точку с наибольшей оценкой.
    """

    dimension: int
    radius: float
    argmax: Callable[[Array], Array]


def ball(center, radius: float) -> SupportSet:
    """Задаёт шар. На плоскости это круг вместе с границей.

    dx = x - x0, dy = y - y0, где (x0, y0) задаёт центр.
    Точка внутри или на границе, если dx * dx + dy * dy <= radius * radius.
    В задании центр круга управлений равен (0, 0), радиус равен 1.
    """
    center = np.array(center, dtype=float)
    if center.ndim != 1 or center.size == 0 or not np.isfinite(center).all():
        raise ValueError("Центр должен быть непустым вектором с конечными координатами")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Радиус должен быть конечным и неотрицательным")

    def argmax(q: Array) -> Array:
        """Выбирает точку круга, самую далёкую в направлении q.

        Длина = квадратный корень из qx * qx + qy * qy.
        x = x0 + radius * qx / длина
        y = y0 + radius * qy / длина
        При нулевой длине выбираем центр. Для A₁ при поиске минимума
        q = (0, -h), поэтому на каждом шаге получаем u = (0, -1).
        """
        q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
        # Делим каждую координату на длину. При длине 0 оставляем нули.
        unit_direction = np.divide(q, q_norm, out=np.zeros_like(q), where=q_norm != 0)
        return center + radius * unit_direction

    radius_bound = np.linalg.norm(center) + radius
    return SupportSet(len(center), float(radius_bound), argmax)


def finite_set(points) -> SupportSet:
    """Задаёт список допустимых точек. Для старта из (1, 0) список равен [[1, 0]].

    В задании для любого направления начальная точка одна и та же.
    Её оценка = qx * 1 + qy * 0 = qx.
    """
    points = np.array(points, dtype=float, ndmin=2)
    if points.ndim != 2 or 0 in points.shape or not np.isfinite(points).all():
        raise ValueError("Точки должны образовывать непустую таблицу с конечными координатами")

    def argmax(q: Array) -> Array:
        """Сравнивает оценки точек и возвращает лучшую точку.

        Оценка = qx * x + qy * y. В задании всегда выбирается (1, 0).
        При равенстве выбираем первую точку с наибольшей оценкой.
        """
        scores = q @ points.T
        best_index = np.argmax(scores, axis=-1)
        return points[best_index]

    radius_bound = np.linalg.norm(points, axis=1).max()
    return SupportSet(points.shape[1], float(radius_bound), argmax)


class Reachability:
    """Делит время на равные шаги. На каждом шаге управление постоянно.

    Для внутреннего многоугольника предполагаем, что начальное множество выпукло.
    В задании начальная точка одна, поэтому это условие выполнено.
    """

    def __init__(self, A, initial: SupportSet, controls: SupportSet,
                 t0: float, t: float, steps: int = 128):
        """Готовит матрицы для одного шага и для всего пути.

        duration = t - t0
        h = duration / steps
        При t0 = 0, t = pi и steps = 512 получаем h = pi / 512.
        """
        A = np.asarray(A, dtype=float)
        n = initial.dimension
        if A.shape != (n, n) or not np.isfinite(A).all() or controls.dimension != n:
            raise ValueError("Размеры матрицы A, начальных состояний и управлений должны совпадать")
        if not np.isfinite([t0, t]).all() or t < t0:
            raise ValueError("Моменты времени должны быть конечными, причём t ≥ t₀")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("Число шагов должно быть положительным целым")

        self.initial = initial
        self.controls = controls
        self.times = np.linspace(t0, t, steps + 1)
        duration = t - t0
        h = duration / steps

        # Новое положение = положение без управления + сдвиг от управления.
        # F показывает, куда попадём за шаг без управления.
        # H переводит управление на этом шаге в сдвиг за тот же шаг.
        # expm вычисляет обе матрицы сразу. Этот способ работает и при A = 0.
        block = np.zeros((2 * n, 2 * n))
        block[:n, :n] = A
        block[:n, n:] = np.eye(n)
        transition = expm(h * block)
        self.F = transition[:n, :n]
        self.H = transition[:n, n:]
        # F_total отвечает за движение без управления за всё время.
        self.F_total = expm(duration * A)

        # G[k] учитывает, как сдвиг на шаге k повлияет на конечное положение.
        # Начинаем с последнего шага. G[511] = H, G[510] = F @ G[511].
        self.G = np.empty((steps, n, n))
        self.G[-1] = self.H
        for k in range(steps - 2, -1, -1):
            self.G[k] = self.F @ self.G[k + 1]

        # Оцениваем, сколько можно потерять, меняя управление только на границах шагов.
        # mu ограничивает рост длины при свободном движении.
        symmetric_part = (A + A.T) / 2
        mu = np.linalg.eigvalsh(symmetric_part)[-1]
        growth = np.exp(max(0.0, mu) * duration)
        L = np.linalg.norm(A, 2) * growth
        # Для A1 получаем L = 0, ошибка равна 0.
        # Для A2 в нашем задании L = 1, запас = pi * pi / (3 * 512).
        self.error = float(controls.radius * L * duration * h / 3)

    def extremals(self, directions):
        """Для каждого направления находит опорную точку и её опорное значение.

        Конечная точка = конец без управления + сдвиг от всех управлений.
        Опорное значение = px * x + py * y для найденной точки (x, y).
        Для A1 ищем нижнюю точку, поэтому px = 0 и py = -1.
        Получаем точку (1, -pi) и значение 0 * 1 + (-1) * (-pi) = pi.

        Возвращает значения, конечные точки, начальные точки и управления.
        """
        p = np.atleast_2d(np.asarray(directions, dtype=float))
        if p.ndim != 2 or p.shape[1] != self.initial.dimension or not np.isfinite(p).all():
            raise ValueError("Направления должны быть векторами размерности состояния с конечными координатами")

        initial_directions = np.empty_like(p)
        step_directions = np.empty((len(p), len(self.G), self.initial.dimension))
        # 1. Считаем, какое направление на каждом шаге выгодно для конечной цели.
        # d обозначает номер направления, k обозначает номер шага.
        # Меняем строки и столбцы в каждой матрице G, сохраняя порядок шагов.
        G_transposed = self.G.swapaxes(1, 2)
        for d, p_d in enumerate(p):
            initial_directions[d] = self.F_total.T @ p_d
            # Для одного шага q = G[k].T @ p_d. Здесь считаем все шаги сразу.
            step_directions[d] = G_transposed @ p_d

        # 2. Выбираем старт и управления с наибольшей оценкой.
        # В задании старт всегда (1, 0). Управление на разных шагах может меняться.
        initial_states = self.initial.argmax(initial_directions)
        step_controls = self.controls.argmax(step_directions)

        endpoints = np.empty_like(p)
        support = np.empty(len(p))
        for d, p_d in enumerate(p):
            # 3. Формула Коши. Сначала находим конец пути без управления.
            free_endpoint = self.F_total @ initial_states[d]

            # Прибавляем вклад каждого шага. Для A1 при двух шагах
            # сдвиг по y = (-pi / 2) + (-pi / 2) = -pi.
            control_displacement = np.zeros(self.initial.dimension)
            for k, G_k in enumerate(self.G):
                u_k = step_controls[d, k]
                step_displacement = G_k @ u_k
                control_displacement = control_displacement + step_displacement

            # 4. Опорная точка. x = x_без_управления + сдвиг_x, аналогично для y.
            endpoints[d] = free_endpoint + control_displacement

            # 5. Опорное значение. На плоскости это px * x + py * y.
            support[d] = p_d @ endpoints[d]
        return support, endpoints, initial_states, step_controls

    def support_bounds(self, directions):
        """Находит нижнюю и верхнюю границы опорного значения.

        Верхняя граница = нижняя граница + запас.
        Для направления длины 1 запас равен self.error.
        """
        lower = self.extremals(directions)[0]
        direction_norms = np.linalg.norm(np.atleast_2d(directions), axis=1)
        margin = self.error * direction_norms
        upper = lower + margin
        return lower, upper

    def trajectory(self, start: Array, controls: Array) -> Array:
        """Вычисляет положение после каждого шага, начиная с точки start.

        При A1 имеем x_new = x + h * ux и y_new = y + h * uy.
        На первом шаге для A1 получаем y_new = 0 + (pi / 512) * (-1) = -pi / 512.
        """
        dimension = self.initial.dimension
        controls = np.asarray(controls, dtype=float)
        if np.shape(start) != (dimension,) or controls.shape != (len(self.G), dimension):
            raise ValueError("Задайте начальное состояние и по одному управлению на интервал")
        states = np.empty((len(self.times), dimension))
        states[0] = start
        for k, u_k in enumerate(controls):
            free_position = self.F @ states[k]
            step_shift = self.H @ u_k
            states[k + 1] = free_position + step_shift
        return states

    def minimize_linear(self, c):
        """Ищет наименьшее значение J = cx * x + cy * y в конце пути.

        В задании J = 0 * x + 1 * y = y. Чем больше -y, тем меньше y.
        Ищем максимум в направлении (0, -1) и меняем знак результата.
        Для A1 опорное значение равно pi, поэтому J = -pi.
        """
        c = np.asarray(c, dtype=float)
        if c.shape != (self.initial.dimension,):
            raise ValueError("Вектор c должен иметь размерность состояния")
        support, endpoints, initial_states, step_controls = self.extremals(-c)
        feasible_cost = -support[0]
        # Нижняя граница = достигнутое значение - запас.
        margin = self.error * np.linalg.norm(c)
        lower_cost = feasible_cost - margin
        return lower_cost, feasible_cost, endpoints[0], initial_states[0], step_controls[0]

    def polygons(self, directions: int = 64):
        """Строит два многоугольника, между границами которых лежит граница X(t).

        Внутренний многоугольник строим по найденным опорным точкам.
        Внешний строим по пересечениям соседних прямых.
        При 12 направлениях угол между соседними направлениями = 360 / 12 = 30 градусов.
        """
        if not isinstance(directions, (int, np.integer)):
            raise ValueError("Число направлений N должно быть целым")
        if self.initial.dimension != 2 or directions < 3:
            raise ValueError("Для построения на плоскости нужны два измерения и не менее трёх направлений")

        # В коде углы заданы в радианах. Полный оборот равен 2 * pi.
        full_turn = 2 * np.pi
        indices = np.arange(directions)
        angles = full_turn * indices / directions
        normals = np.column_stack((np.cos(angles), np.sin(angles)))
        support, reachable_points, _, _ = self.extremals(normals)
        inner = convex_hull_2d(reachable_points)
        # Если все направления дают одну точку и запас равен нулю,
        # обе оценки совпадают. Пересечение прямых лишь добавило бы округление.
        if len(inner) == 1 and self.error == 0:
            return inner, inner.copy()

        # Для каждой внешней прямой px * x + py * y = b.
        # b = опорное значение + запас. Для A1 запас равен нулю.
        offsets = support + self.error
        vertices = np.empty_like(normals)
        for i, p_i in enumerate(normals):
            j = (i + 1) % len(normals)
            # Решаем два уравнения с неизвестными x и y. После последней прямой берём первую.
            # Для A1 при 0 и 30 градусах уравнения с округлением имеют вид
            # 1 * x + 0 * y = 4.14159
            # 0.866025 * x + 0.5 * y = 4.00762
            # Получаем внешнюю вершину (4.14159, 0.84179).
            equations = np.array([p_i, normals[j]])
            right_side = np.array([offsets[i], offsets[j]])
            vertices[i] = np.linalg.solve(equations, right_side)

        # Для каждой вершины проверяем все ограничения px * x + py * y <= b.
        # Небольшой допуск учитывает округление чисел.
        scale = max(np.abs(offsets).max(), np.abs(vertices).max())
        tolerance = 100 * np.finfo(float).eps * directions * scale
        # Проверяем по частям, чтобы не хранить таблицу N × N при больших N.
        for first in range(0, len(vertices), 128):
            batch = vertices[first:first + 128]
            scores = batch @ normals.T
            excess = scores - offsets
            if np.max(excess) > tolerance:
                raise ArithmeticError("Пересечения соседних прямых выходят за пределы опорных полуплоскостей")
        outer = convex_hull_2d(vertices)
        return inner, outer


def convex_hull_2d(points: Array) -> Array:
    """Выбирает вершины наименьшего выпуклого многоугольника, содержащего все точки.

    При N = 12 внутренний многоугольник строим по 12 опорным точкам.
    Для внешнего берём пересечения соседних прямых.
    """
    points = np.unique(points, axis=0)
    if len(points) < 3:
        return points

    # Для устойчивости вычислений сдвигаем и масштабируем координаты.
    # Новая координата = (координата - координата первой точки) / размер.
    extent = np.ptp(points, axis=0).max()
    scaled = (points - points[0]) / extent
    # Проверяем, лежат ли точки практически на одной прямой.
    _, singular, axes = np.linalg.svd(scaled, full_matrices=False)
    if singular[1] <= 64 * np.finfo(float).eps * singular[0]:
        # Для отрезка берём две крайние проекции на его направление.
        coordinate = scaled @ axes[0]
        first = np.argmin(coordinate)
        last = np.argmax(coordinate)
        return points[[first, last]]
    # Берём крайние точки в порядке обхода против часовой стрелки.
    vertex_indices = ConvexHull(scaled).vertices
    return points[vertex_indices]


def cross_2d(a: Array, b: Array):
    """Определяет направление поворота от a к b.

    Результат = ax * by - ay * bx. Плюс означает поворот влево, минус вправо.
    Знак показывает, с какой стороны ребра лежит проверяемая точка.
    """
    ax = a[..., 0]
    ay = a[..., 1]
    bx = b[..., 0]
    by = b[..., 1]
    return ax * by - ay * bx


def nearest_point(polygon: Array, target: Array) -> Array:
    """Находит ближайшую к цели точку выпуклого многоугольника.

    Если цель внутри, расстояние равно 0. Иначе проверяем каждую сторону.
    Квадрат расстояния = dx * dx + dy * dy.
    Для оценки зазора берём вершину P⁺ и ищем ближайшую к ней точку P⁻.
    """
    if len(polygon) == 1:
        return polygon[0]
    target = np.asarray(target)
    next_vertices = np.roll(polygon, -1, axis=0)
    edges = next_vertices - polygon
    to_target = target - polygon
    if len(polygon) >= 3 and np.all(cross_2d(edges, to_target) >= 0):
        return target

    # Точка на стороне = начало + доля * (конец - начало).
    # Доля 0 даёт начало, 0.5 даёт середину, 1 даёт конец.
    # Если ближайшая точка прямой за пределами стороны, выбираем ближайший конец.
    numerator = np.sum(to_target * edges, axis=1)
    squared_lengths = np.sum(edges * edges, axis=1)
    fraction = numerator / squared_lengths
    fraction = np.clip(fraction, 0, 1)
    projections = polygon + fraction[:, None] * edges
    distances = np.linalg.norm(projections - target, axis=1)
    return projections[np.argmin(distances)]
