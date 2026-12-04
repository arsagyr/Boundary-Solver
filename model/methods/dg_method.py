import numpy as np
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl

def solve_dg(msh, params, facet_tags, k, f):
    """
    Решает задачу разрывным методом Галеркина (DG0) с IPDG-формулировкой.
    Использует Nitsche для граничных условий Дирихле.
        """
    V = fem.functionspace(msh, ("DG", 0))  # Кусочно-постоянные функции

    # 2. Определение пробной и тестовой функций
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    # 3. Параметры для DG-формулировки
    n = ufl.FacetNormal(msh)
    h = ufl.CellDiameter(msh)
    alpha = 10.0  # Параметр штрафа (penalty parameter)

    # 4. Скачок и среднее на внутренних гранях
    # Для DG0 градиент внутри ячейки равен нулю, но скачок функции отличен от нуля
    def jump(w):
        return w('+') - w('-')

    # 5. Вариационная формулировка для DG0 (метод внутреннего штрафа)
    # Для DG0 объемный интеграл от градиента равен нулю, поэтому остаются только поверхностные слагаемые
    a = (
        alpha / h('+') * ufl.inner(jump(u), jump(v)) * ufl.dS
    )
    # Для DG0 на границе Дирихле (например, u=0 на всей границе)
    # Граничные условия накладываются слабо через поверхностные интегралы
    a += alpha / h * ufl.inner(u, v) * ufl.ds

    # 6. Правая часть (источник f)
    x = ufl.SpatialCoordinate(msh)
    f = fem.Constant(msh, default_scalar_type(1.0))
    L = f * v * ufl.dx

    # 7. Решение
    problem = LinearProblem(a, L, bcs=[], petsc_options_prefix="dg")
    uh = problem.solve()
    
    # --- ИНТЕРПОЛЯЦИЯ ДЛЯ ВИЗУАЛИЗАЦИИ ---
    # Создаем непрерывное пространство CG1 на той же сетке
    V_vis = fem.functionspace(msh, ("Lagrange", 1))
    u_vis = fem.Function(V_vis)
    # Интерполируем DG0 решение в CG1
    u_vis.interpolate(uh)
    
    return u_vis  # Возвращаем интерполированную функцию