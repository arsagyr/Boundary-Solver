from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
import ufl
from basix.ufl import element, mixed_element

def solve_mixed(msh, params, facet_tags, k, f):
    """
    Решает задачу смешанным методом (RT1 x DG0).
    Граничные условия Дирихле задаются через Nitsche-подход.
    """
    cell_type = msh.basix_cell()
    rt = element("RT", cell_type, 1)
    dg = element("DG", cell_type, 0)
    V = fem.functionspace(msh, mixed_element([rt, dg]))
    
    (q, u) = ufl.TrialFunctions(V)
    (v, w) = ufl.TestFunctions(V)
    
    # Базовая форма
    a = (1.0/k) * ufl.inner(q, v) * ufl.dx - u * ufl.div(v) * ufl.dx + ufl.div(q) * w * ufl.dx
    L = f * w * ufl.dx
    
    n = ufl.FacetNormal(msh)
    h = ufl.CellDiameter(msh)
    gamma = fem.Constant(msh, 10.0)
    
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    
    for name, bc in params.bcs.items():
        if bc.type == 'dirichlet':
            g_val = fem.Constant(msh, bc.value)
            if facet_tags is not None:
                a += gamma / h * u * ufl.dot(v, n) * ds(bc.tag)
                L += gamma / h * g_val * ufl.dot(v, n) * ds(bc.tag)
            else:
                a += gamma / h * u * ufl.dot(v, n) * ds
                L += gamma / h * g_val * ufl.dot(v, n) * ds
                
        elif bc.type == 'robin':
            h_val = fem.Constant(msh, bc.h)
            g_val = fem.Constant(msh, bc.value)
            if facet_tags is not None:
                a += h_val * u * ufl.dot(v, n) * ds(bc.tag)
                L += h_val * g_val * ufl.dot(v, n) * ds(bc.tag)
            else:
                a += h_val * u * ufl.dot(v, n) * ds
                L += h_val * g_val * ufl.dot(v, n) * ds
                
        # Нейман в смешанном методе обычно естественный, 
        # но можно добавить явно, если нужно.
        
    problem = LinearProblem(a, L, bcs=[], petsc_options_prefix="mixed")
    uh = problem.solve()
    
    # Извлекаем скалярную часть для визуализации
    u_dg = uh.sub(1).collapse()
    V_vis = fem.functionspace(msh, ("Lagrange", 1))
    u_vis = fem.Function(V_vis)
    u_vis.interpolate(u_dg)
    return u_vis