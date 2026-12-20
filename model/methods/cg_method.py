import numpy as np
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl

PETSC_OPTS = {"ksp_type": "preonly", "pc_type": "lu"}


def solve_cg(msh, params, facet_tags, k, f, frames=None):
    """
    Классический метод конечных элементов (CG1), стационарный и нестационарный режимы.

    Конвенции граничных условий:
      dirichlet:  u = value
      neumann:    k du/dn = value
      robin:     -k du/dn = h (u - value)
    Все условия привязываются к граням по bc.tag через facet_tags.

    Параметр k может быть:
      - числом (int/float)           -> fem.Constant на всей области
      - fem.Function (DG0/P1)        -> кусочный/пространственно-зависимый k
      - UFL-выражением               -> используется как есть
    Параметр params.c в нестационарном режиме тоже может быть числом
    или fem.Function (кусочная теплоёмкость).
    """
    if facet_tags is None:
        raise ValueError("solve_cg: нужны facet_tags (теги граней).")

    dim = params.dim
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    # --- k: число -> Constant, Function/UFL -> как есть ---
    if isinstance(k, (int, float, np.integer, np.floating)):
        k_func = fem.Constant(msh, default_scalar_type(float(k)))
    else:
        k_func = k

    # --- f: аналогично (на случай кусочного источника) ---
    if isinstance(f, (int, float, np.integer, np.floating)):
        f_func = fem.Constant(msh, default_scalar_type(float(f)))
    else:
        f_func = f

    # Базовая форма (диффузия)
    a = k_func * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f_func * v * ufl.dx

    # Реакция
    if params.equation_type == 'reaction':
        r = fem.Constant(msh, default_scalar_type(params.r))
        a += r * u * v * ufl.dx

    bcs = []
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    for name, bc in params.bcs.items():
        # В 1D (тонкий прямоугольник) верх и низ — естественно изолированы
        if dim == 1 and name in ('top', 'bottom'):
            continue

        if bc.type == 'dirichlet':
            facets = facet_tags.find(bc.tag)
            dofs = fem.locate_dofs_topological(V, fdim, facets)
            bcs.append(fem.dirichletbc(default_scalar_type(bc.value), dofs, V))

        elif bc.type == 'neumann':
            q_val = fem.Constant(msh, default_scalar_type(bc.value))
            L += q_val * v * ds(bc.tag)

        elif bc.type == 'robin':
            h_val = fem.Constant(msh, default_scalar_type(bc.h))
            g_val = fem.Constant(msh, default_scalar_type(bc.value))
            a += h_val * u * v * ds(bc.tag)
            L += h_val * g_val * v * ds(bc.tag)

    # --- НЕСТАЦИОНАРНАЯ ЗАДАЧА (неявный Эйлер) ---
    if params.is_transient:
        # c: число -> Constant, Function/UFL -> как есть
        if isinstance(params.c, (int, float, np.integer, np.floating)):
            c_func = fem.Constant(msh, default_scalar_type(float(params.c)))
        else:
            c_func = params.c

        M = c_func * u * v * ufl.dx
        u_n = fem.Function(V)
        u_n.x.array[:] = 0.0

        lhs = M + params.dt * a
        rhs = ufl.action(M, u_n) + params.dt * L

        # Задача создаётся один раз: матрица остаётся той же,
        # правая часть пересобирается при каждом solve() из актуального u_n.
        problem = LinearProblem(lhs, rhs, bcs=bcs,
                                petsc_options=PETSC_OPTS,
                                petsc_options_prefix="transient_")

        num_steps = max(1, int(round(params.T / params.dt)))

        # Кадры для анимации: не более ~100, всегда включая t=0 и последний шаг
        stride = max(1, num_steps // 100)
        if frames is not None:
            frames.append((0.0, u_n.x.array.real.copy()))

        for step in range(1, num_steps + 1):
            uh = problem.solve()
            u_n.x.array[:] = uh.x.array
            u_n.x.scatter_forward()
            if frames is not None and (step % stride == 0 or step == num_steps):
                frames.append((step * params.dt, u_n.x.array.real.copy()))

        return u_n, u_n, msh

    # --- СТАЦИОНАРНАЯ ЗАДАЧА ---
    problem = LinearProblem(a, L, bcs=bcs,
                            petsc_options=PETSC_OPTS,
                            petsc_options_prefix="static_")
    uh = problem.solve()
    return uh, uh, msh