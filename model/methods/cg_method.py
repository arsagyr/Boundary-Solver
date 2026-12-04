import numpy as np
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
import ufl

def solve_cg(msh, params, facet_tags, k, f):
    """
    Решает задачу классическим методом конечных элементов (CG1).
    Поддерживает стационарный и нестационарный режимы.
    """
    dim = params.dim
    V = fem.functionspace(msh, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    
    # Базовая форма (диффузия)
    a = k * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx
    
    # Добавление реакции
    if params.equation_type == 'reaction':
        r = fem.Constant(msh, params.r)
        a += r * u * v * ufl.dx
        
    bcs = []
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    
    # Граничные условия
    for name, bc in params.bcs.items():
        if name in ['top', 'bottom'] and dim == 1:
            continue
        
        if bc.type == 'dirichlet':
            if facet_tags is not None:
                dofs = fem.locate_dofs_topological(V, msh.topology.dim - 1, facet_tags.find(bc.tag))
            else:
                def boundary(x, name=name):
                    if name == 'left': return np.isclose(x[0], 0)
                    if name == 'right': return np.isclose(x[0], 1)
                    if name == 'bottom': return np.isclose(x[1], 0)
                    if name == 'top': return np.isclose(x[1], 0.05) if dim == 1 else np.isclose(x[1], 1)
                    return np.zeros(x.shape[1], dtype=bool)
                dofs = fem.locate_dofs_geometrical(V, boundary)
            bcs.append(fem.dirichletbc(fem.Constant(msh, bc.value), dofs, V))
            
        elif bc.type == 'neumann':
            q_val = fem.Constant(msh, bc.value)
            if facet_tags is not None:
                L += q_val * v * ds(bc.tag)
            else:
                L += q_val * v * ds
        elif bc.type == 'robin':
            h_val = fem.Constant(msh, bc.h)
            g_val = fem.Constant(msh, bc.value)
            if facet_tags is not None:
                a += h_val * u * v * ds(bc.tag)
                L += h_val * g_val * v * ds(bc.tag)
            else:
                a += h_val * u * v * ds
                L += h_val * g_val * v * ds

    # --- НЕСТАЦИОНАРНАЯ ЗАДАЧА ---
    if params.is_transient:
        M = params.c * u * v * ufl.dx
        u_n = fem.Function(V)
        u_n.interpolate(lambda x: np.zeros(x.shape[1])) 
        
        lhs = M + params.dt * a
        rhs = ufl.action(M, u_n) + params.dt * L
        
        num_steps = int(params.T / params.dt)
        for step in range(num_steps):
            problem = LinearProblem(lhs, rhs, bcs=bcs, petsc_options_prefix=f"transient_{step}")
            uh = problem.solve()
            u_n.x.array[:] = uh.x.array
            
        return u_n
        
    # --- СТАЦИОНАРНАЯ ЗАДАЧА ---
    else:
        problem = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="static")
        return problem.solve()