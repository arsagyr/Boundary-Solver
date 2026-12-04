import numpy as np
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl

from model.mesh_utils import dg0_to_p1

PETSC_OPTS = {"ksp_type": "preonly", "pc_type": "lu"}


def solve_dg(msh, params, facet_tags, k, f):
    """
    DG0: двухточечная схема потока (TPFA), эквивалентная методу конечных объёмов.

    Для кусочно-постоянных функций градиент в ячейке равен нулю, поэтому вместо
    IPDG используется поток через грань k*(u_K - u_L)/d, где d — расстояние
    между центроидами соседних ячеек (для треугольников d = 2(V+ + V-)/(3A)).

    Конвенции (совпадают с CG):
      dirichlet:  u = value
      neumann:    k du/dn = value
      robin:     -k du/dn = h (u - value)

    Схема точна, когда отрезок между центроидами ортогонален грани;
    на неортогональных сетках возможна потеря согласованности.
    Рассчитана на треугольные сетки.
    """
    if facet_tags is None:
        raise ValueError("solve_dg: нужны facet_tags (теги граней).")

    dim = params.dim
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("DG", 0))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    vol = ufl.CellVolume(msh)
    area = ufl.FacetArea(msh)
    d_int = 2.0 * (vol('+') + vol('-')) / (3.0 * area('+'))  # между центроидами
    d_bnd = 2.0 * vol / (3.0 * area)                          # центроид -> грань

    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    # Внутренние грани
    a = (k / d_int) * (u('+') - u('-')) * (v('+') - v('-')) * ufl.dS
    # Источник
    L = f * v * ufl.dx

    # Граничные условия
    for name, bc in params.bcs.items():
        if dim == 1 and name in ('top', 'bottom'):
            continue

        if bc.type == 'dirichlet':
            g = fem.Constant(msh, default_scalar_type(bc.value))
            a += (k / d_bnd) * u * v * ds(bc.tag)
            L += (k / d_bnd) * g * v * ds(bc.tag)

        elif bc.type == 'neumann':
            q_val = fem.Constant(msh, default_scalar_type(bc.value))
            L += q_val * v * ds(bc.tag)

        elif bc.type == 'robin':
            h = fem.Constant(msh, default_scalar_type(bc.h))
            g = fem.Constant(msh, default_scalar_type(bc.value))
            # Последовательное соединение сопротивлений: полуячейка + конвекция
            h_eff = 1.0 / (d_bnd / k + 1.0 / h)
            a += h_eff * u * v * ds(bc.tag)
            L += h_eff * g * v * ds(bc.tag)

    problem = LinearProblem(a, L, bcs=[],
                            petsc_options=PETSC_OPTS,
                            petsc_options_prefix="dg_")
    uh = problem.solve()

    # DG0 -> P1 для визуализации (усреднение по площади соседних ячеек)
    u_vis = dg0_to_p1(msh, uh)

    return u_vis, uh, msh