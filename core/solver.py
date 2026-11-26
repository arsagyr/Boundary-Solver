import numpy as np
import dolfinx
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem  
from mpi4py import MPI
import ufl
import pyvista as pv

def solve_fenics(params):
    """Решает задачу и возвращает PyVista UnstructuredGrid."""
    # 1. Сетка и пространство
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 64, 64)
    V = fem.functionspace(msh, ("Lagrange", 1))
    
    # 2. Параметры
    k = fem.Constant(msh, params['k'])
    f = fem.Constant(msh, params['f'])
    
    # 3. Базовые формы
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    
    a = k * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx
    
    bcs = []
    ds = ufl.Measure("ds", domain=msh)
    
    # 4. Обработка условий
    for name, bc in params['bcs'].items():
        if bc['type'] == 'dirichlet':
            def boundary(x, name=name):
                if name == 'left': return np.isclose(x[0], 0)
                if name == 'right': return np.isclose(x[0], 1)
                if name == 'bottom': return np.isclose(x[1], 0)
                if name == 'top': return np.isclose(x[1], 1)
            dofs = fem.locate_dofs_geometrical(V, boundary)
            bcs.append(fem.dirichletbc(fem.Constant(msh, bc['value']), dofs, V))
            
        elif bc['type'] == 'neumann':
            L += fem.Constant(msh, bc['value']) * v * ds
            
        elif bc['type'] == 'robin':
            h = bc.get('h', 1.0)
            u_inf = bc['value']
            a += fem.Constant(msh, h) * u * v * ds
            L += fem.Constant(msh, h * u_inf) * v * ds

    # 5. Решение
    problem = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="Решение")
    uh = problem.solve()
    
    # 6. Конвертация в PyVista
    return _fenics_to_pyvista(msh, uh)

def _fenics_to_pyvista(msh, u):
    """Утилита для перевода данных FEniCSx в формат PyVista."""
    # Берём только первые 3 столбца (x, y, z) и отбрасываем лишние
    coords = msh.geometry.x[:, :3].copy()
    cells = msh.topology.connectivity(2, 0).array.reshape(-1, 3)
    cells_pv = np.hstack([np.full((len(cells), 1), 3), cells]).flatten()
    
    grid = pv.UnstructuredGrid(cells_pv, np.full(len(cells), pv.CellType.TRIANGLE), coords)
    grid.point_data["u"] = u.x.array.real
    return grid