import numpy as np
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl

from model.mesh_utils import dg0_to_p1

PETSC_OPTS = {"ksp_type": "preonly", "pc_type": "lu"}


def solve_dg(msh, params, facet_tags, k, f):
    """
    DG0: двухточечная схема потока (TPFA), эквивалентная методу конечных объёмов.

    Поддерживает кусочный k (fem.Function(DG0)): на внутренних гранях
    используется строгая TPFA-проводимость с гармоническим средним k.

    Конвенции (совпадают с CG):
      dirichlet:  u = value
      neumann:    k du/dn = value
      robin:     -k du/dn = h (u - value)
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

    # --- k и f: число -> Constant, Function -> как есть ---
    if isinstance(k, (int, float, np.integer, np.floating)):
        k_func = fem.Constant(msh, default_scalar_type(float(k)))
    else:
        k_func = k
    if isinstance(f, (int, float, np.integer, np.floating)):
        f_func = fem.Constant(msh, default_scalar_type(float(f)))
    else:
        f_func = f

    vol = ufl.CellVolume(msh)
    area = ufl.FacetArea(msh)

    # Полурасстояния от центроидов до грани
    A_f = area('+')
    d_plus  = 2.0 * vol('+') / (3.0 * A_f)
    d_minus = 2.0 * vol('-') / (3.0 * A_f)

    # Строгая TPFA-проводимость на внутренней грани:
    # T_f = 1 / (d_+/k_+ + d_-/k_-)
    T_int = 1.0 / (d_plus / k_func('+') + d_minus / k_func('-'))

    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    # Внутренние грани
    a = T_int * (u('+') - u('-')) * (v('+') - v('-')) * ufl.dS
    L = f_func * v * ufl.dx

    # Полурасстояние от центроида до граничной грани
    d_bnd = 2.0 * vol / (3.0 * area)

    # Граничные условия
    for name, bc in params.bcs.items():
        if dim == 1 and name in ('top', 'bottom'):
            continue

        if bc.type == 'dirichlet':
            g = fem.Constant(msh, default_scalar_type(bc.value))
            a += (k_func / d_bnd) * u * v * ds(bc.tag)
            L += (k_func / d_bnd) * g * v * ds(bc.tag)

        elif bc.type == 'neumann':
            q_val = fem.Constant(msh, default_scalar_type(bc.value))
            L += q_val * v * ds(bc.tag)

        elif bc.type == 'robin':
            h = fem.Constant(msh, default_scalar_type(bc.h))
            g = fem.Constant(msh, default_scalar_type(bc.value))
            h_eff = 1.0 / (d_bnd / k_func + 1.0 / h)
            a += h_eff * u * v * ds(bc.tag)
            L += h_eff * g * v * ds(bc.tag)

    problem = LinearProblem(a, L, bcs=[],
                            petsc_options=PETSC_OPTS,
                            petsc_options_prefix="dg_")
    uh = problem.solve()

    u_vis = dg0_to_p1(msh, uh)
    return u_vis, uh, msh