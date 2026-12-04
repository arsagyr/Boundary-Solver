import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
import dolfinx.io
import pyvista as pv
from model.problem import ProblemParams
from model.methods.cg_method import solve_cg
from model.methods.dg_method import solve_dg
from model.methods.mixed_method import solve_mixed

def solve_fenics(params: ProblemParams):
    dim = params.dim
    method = params.method
    
    # 1. Загрузка или генерация сетки
    facet_tags = None
    if params.mesh_file:
        from dolfinx.io import gmsh as gmshio
        mesh_data = gmshio.read_from_msh(params.mesh_file, MPI.COMM_WORLD, rank=0, gdim=dim)
        msh = mesh_data.mesh
        facet_tags = mesh_data.facet_tags
    else:
        if dim == 1:
            # Тонкий прямоугольник для 1D
            msh = mesh.create_rectangle(
                MPI.COMM_WORLD, 
                [np.array([0.0, 0.0]), np.array([1.0, 0.05])], 
                [64, 1]
            )
        else:
            msh = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
            
    k = fem.Constant(msh, params.k)
    f = fem.Constant(msh, params.f)
    
    # 2. Диспетчеризация по методу
    if method == 'mixed' and dim == 2:
        u_vis = solve_mixed(msh, params, facet_tags, k, f)
    elif method == 'dg':
        u_vis = solve_dg(msh, params, facet_tags, k, f)
    else:
        # По умолчанию CG1
        u_vis = solve_cg(msh, params, facet_tags, k, f)
        
    # 3. Конвертация в PyVista
    return _fenics_to_pyvista(msh, u_vis)

def _fenics_to_pyvista(msh, u):
    """Вспомогательная функция для конвертации FEniCSx -> PyVista."""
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