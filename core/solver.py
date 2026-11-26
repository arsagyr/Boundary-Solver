import numpy as np
from mpi4py import MPI
import dolfinx
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
import ufl
from basix.ufl import element, mixed_element
import pyvista as pv

def solve_fenics(params):
    dim = params.get('dim', 2)
    method = params.get('method', 'cg')
    
    # 1. Сетка
    if dim == 1:
        msh = mesh.create_unit_interval(MPI.COMM_WORLD, 64)
    else:
        msh = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
    
    cell_type = msh.basix_cell()
    
    # 2. Параметры
    k = fem.Constant(msh, params['k'])
    f = fem.Constant(msh, params['f'])
    
    # 3. Выбор метода
    if method == 'mixed' and dim == 2:
        # --- Смешанный метод (RT1 x DG0) ---
        rt = element("RT", cell_type, 1)
        dg = element("DG", cell_type, 0)
        mixed_el = mixed_element([rt, dg])
        V = fem.functionspace(msh, mixed_el)
        
        (q, u) = ufl.TrialFunctions(V)
        (v, w) = ufl.TestFunctions(V)
        
        a = (1.0/k) * ufl.inner(q, v) * ufl.dx - u * ufl.div(v) * ufl.dx + ufl.div(q) * w * ufl.dx
        L = f * w * ufl.dx
        bcs = [] # В этой версии граничные условия для смешанного метода не применяются
        ds = ufl.Measure("ds", domain=msh)
        
    else:
        # --- Классический метод (CG1) ---
        V = fem.functionspace(msh, ("Lagrange", 1))
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        
        a = k * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = f * v * ufl.dx
        bcs = []
        ds = ufl.Measure("ds", domain=msh)
        
        for name, bc in params['bcs'].items():
            if name in ['left', 'right'] and dim == 1:
                pass # Обрабатываем ниже
            elif name in ['top', 'bottom'] and dim == 1:
                continue # Пропускаем в 1D
            
            if bc['type'] == 'dirichlet':
                def boundary(x, name=name):
                    if name == 'left': return np.isclose(x[0], 0)
                    if name == 'right': return np.isclose(x[0], 1)
                    if name == 'bottom': return np.isclose(x[1], 0)
                    if name == 'top': return np.isclose(x[1], 1)
                    return np.zeros(x.shape[1], dtype=bool)
                dofs = fem.locate_dofs_geometrical(V, boundary)
                bcs.append(fem.dirichletbc(fem.Constant(msh, bc['value']), dofs, V))
                
            elif bc['type'] == 'neumann':
                L += fem.Constant(msh, bc['value']) * v * ds
            elif bc['type'] == 'robin':
                h = bc.get('h', 1.0)
                u_inf = bc['value']
                a += fem.Constant(msh, h) * u * v * ds
                L += fem.Constant(msh, h * u_inf) * v * ds

    # 4. Решение
    problem = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="my_solver")
    uh = problem.solve()
    
    # 5. Подготовка к визуализации
    if method == 'mixed' and dim == 2:
        u_dg = uh.sub(1).collapse()
        V_vis = fem.functionspace(msh, ("Lagrange", 1))
        u_vis = fem.Function(V_vis)
        u_vis.interpolate(u_dg)
        return _fenics_to_pyvista(msh, u_vis)
    else:
        return _fenics_to_pyvista(msh, uh)

def _fenics_to_pyvista(msh, u):
    coords = msh.geometry.x[:, :3].copy()
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 2))])
    elif coords.shape[1] == 2:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])

    cells = msh.topology.connectivity(msh.topology.dim, 0).array.reshape(-1, msh.topology.dim + 1)
    cell_type = pv.CellType.LINE if msh.topology.dim == 1 else pv.CellType.TRIANGLE
    cells_pv = np.hstack([np.full((len(cells), 1), cells.shape[1]), cells]).flatten()

    grid = pv.UnstructuredGrid(cells_pv, np.full(len(cells), cell_type), coords)
    grid.point_data["u"] = u.x.array.real
    return grid