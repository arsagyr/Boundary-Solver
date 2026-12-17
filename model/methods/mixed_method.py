from dolfinx import fem, default_scalar_type, mesh
from dolfinx.fem.petsc import LinearProblem
import ufl
from basix.ufl import element, mixed_element
import numpy as np
 
from model.mesh_utils import dg0_to_p1
 
 
def _flux_lift(msh, V_flux_sub, facets, g_value, facet_tags, tag):
    """
    Строит функцию в RT1, у которой на заданных гранях q·n = g (g — константа).
 
    Для RT1 на каждой грани ровно один DOF, а нормальная компонента на грани
    зависит только от него. Поэтому значение DOF = b / d, где
        b = ∫ g (r·n) ds,   d = ∫ (r·n)(r·n) ds   (диагональ матрицы).
    Это даёт верный знак/ориентацию без ручной работы с нормалями.
    Реализация рассчитана на последовательный запуск (serial).
    """
    n = ufl.FacetNormal(msh)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    ds_bc = ds(tag) if facet_tags is not None else ds
 
    q_ = ufl.TrialFunction(V_flux_sub)
    r_ = ufl.TestFunction(V_flux_sub)
    g = fem.Constant(msh, default_scalar_type(g_value))
 
    b_form = fem.form(g * ufl.dot(r_, n) * ds_bc)
    m_form = fem.form(ufl.dot(q_, n) * ufl.dot(r_, n) * ds_bc)
 
    b = fem.assemble_vector(b_form).array
    d = fem.assemble_matrix(m_form).to_scipy().diagonal()
 
    g_func = fem.Function(V_flux_sub)
    fdim = msh.topology.dim - 1
    dofs = fem.locate_dofs_topological(V_flux_sub, fdim, facets)
    g_func.x.array[dofs] = b[dofs] / d[dofs]
    return g_func
 
 
def solve_mixed(msh, params, facet_tags, k, f):
    """
    Смешанный метод (RT1 x DG0): q = k grad(u), div q = -f.
 
    Соответствие граничных условий в смешанной постановке:
      - Дирихле (u = g)            -> естественное: ∫ g (r·n) ds в правой части
      - Нейман  (q·n = g)          -> существенное: DirichletBC на RT1
      - Робин (-k du/dn = h(u-u∞)) -> естественное: u = u∞ - (q·n)/h на границе
    """
    cell_type = msh.basix_cell()
    tdim = msh.topology.dim
    fdim = tdim - 1
 
    # 1. Смешанное пространство
    V_flux = element("RT", cell_type, 1, dtype=default_scalar_type)
    V_pressure = element("DG", cell_type, 0, dtype=default_scalar_type)
    W = fem.functionspace(msh, mixed_element([V_flux, V_pressure]))
    V_flux_sub, _ = W.sub(0).collapse()
 
    (q, u) = ufl.TrialFunctions(W)
    (r, v) = ufl.TestFunctions(W)
 
    # 2. Параметры
    # --- Было:
    # kinv = fem.Constant(msh, default_scalar_type(1.0 / params.k))
    # --- Стало:
    # k передаётся уже как Function (DG0) из solver.py либо строится здесь
    if isinstance(k, (int, float)):
        # обратная совместимость: скаляр
        k_func = fem.Constant(msh, default_scalar_type(k))
    else:
        k_func = k  # fem.Function в DG0

    kinv = 1.0 / k_func
    f_val = fem.Constant(msh, default_scalar_type(params.f))
    n = ufl.FacetNormal(msh)

    # 3. Базовая форма
    a = ufl.inner(kinv * q, r) * ufl.dx \
        + ufl.div(r) * u * ufl.dx \
        + ufl.div(q) * v * ufl.dx
    L = - f_val * v * ufl.dx
 

 
    # Связность нужна до locate_dofs_topological
    msh.topology.create_connectivity(fdim, tdim)
 
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
 
    # 4. Граничные условия
    bcs = []
    for name, bc in params.bcs.items():
        ds_bc = ds(bc.tag) if facet_tags is not None else ds
 
        if bc.type == 'dirichlet':
            # u = g  -> естественное условие
            g = fem.Constant(msh, default_scalar_type(bc.value))
            L += g * ufl.dot(r, n) * ds_bc
 
        elif bc.type == 'neumann':
            # q·n = g -> существенное условие на RT1
            if facet_tags is not None:
                facets = facet_tags.find(bc.tag)
            else:
                facets = mesh.exterior_facet_indices(msh.topology)
 
            if abs(bc.value) < 1e-12:
                g_func = fem.Function(V_flux_sub)  # нули
            else:
                g_func = _flux_lift(msh, V_flux_sub, facets, bc.value,
                                    facet_tags, bc.tag)
 
            # Пара DOF: (индексы в W.sub(0), индексы в V_flux_sub)
            dofs = fem.locate_dofs_topological((W.sub(0), V_flux_sub), fdim, facets)
            bcs.append(fem.dirichletbc(g_func, dofs, W.sub(0)))
 
        elif bc.type == 'robin':
            # -k du/dn = h (u - u_inf), q = k grad u  =>  u = u_inf - (q·n)/h
            h = fem.Constant(msh, default_scalar_type(bc.h))
            u_inf = fem.Constant(msh, default_scalar_type(bc.value))
            a += (1.0 / h) * ufl.dot(q, n) * ufl.dot(r, n) * ds_bc
            L += u_inf * ufl.dot(r, n) * ds_bc
 
    # 5. Решение (прямой решатель для седловой системы)
    problem = LinearProblem(
        a, L, bcs=bcs,
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix="mixed_",
    )
    uh = problem.solve()
 
    # 6. Скалярная часть для визуализации
    u_dg = uh.sub(1).collapse()
    u_vis = dg0_to_p1(msh, u_dg)
 
    return u_vis, uh, msh
 