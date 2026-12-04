import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, plot, default_scalar_type
import pyvista as pv
 
from model.problem import ProblemParams
from model.mesh_utils import BOUNDARY_TAGS, make_facet_tags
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
            top_y = 0.05
            msh = mesh.create_rectangle(
                MPI.COMM_WORLD,
                [np.array([0.0, 0.0]), np.array([1.0, top_y])],
                [64, 1]
            )
        else:
            top_y = 1.0
            msh = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
 
        # Теги границ: left=1, right=2, bottom=3, top=4.
        # Каждое условие привязывается к своей границе по имени.
        facet_tags = make_facet_tags(msh, top_y)
        for name, bc in params.bcs.items():
            if name in BOUNDARY_TAGS:
                bc.tag = BOUNDARY_TAGS[name]
 
    # Проверка тегов: условие с несуществующим тегом иначе молча не применилось бы
    existing = set(np.unique(facet_tags.values).tolist())
    missing = [
        f"{name} (tag={bc.tag})" for name, bc in params.bcs.items()
        if not (dim == 1 and name in ('top', 'bottom')) and bc.tag not in existing
    ]
    if missing:
        raise ValueError(
            "На сетке нет граней с тегами: " + ", ".join(missing)
            + f". Доступные теги: {sorted(existing)}"
        )
 
    k = fem.Constant(msh, default_scalar_type(params.k))
    f = fem.Constant(msh, default_scalar_type(params.f))
 
    frames = []  # кадры анимации (только CG, нестационарный режим)
    if method == 'mixed' and dim == 2:
        u_vis, uh, msh = solve_mixed(msh, params, facet_tags, k, f)
    elif method == 'dg':
        u_vis, uh, msh = solve_dg(msh, params, facet_tags, k, f)
    else:
        u_vis, uh, msh = solve_cg(msh, params, facet_tags, k, f, frames=frames)
 
    grid = _fenics_to_pyvista(u_vis)
 
    anim = None
    if len(frames) > 1:
        times = np.array([t for t, _ in frames])
        data = np.vstack([a for _, a in frames])   # (кадры, точки), порядок как в grid
        anim = (times, data)
 
    return grid, uh, msh, anim
 
 
def _fenics_to_pyvista(u):
    """FEniCSx (P1) -> PyVista. Нумерация вершин согласована с DOF функции."""
    topology, cell_types, geometry = plot.vtk_mesh(u.function_space)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)
    grid.point_data["u"] = u.x.array.real
    return grid
 