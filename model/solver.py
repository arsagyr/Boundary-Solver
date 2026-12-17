import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, plot, default_scalar_type
import pyvista as pv

from model.problem import ProblemParams
from model.mesh_utils import BOUNDARY_TAGS, make_facet_tags, build_k_function
from model.methods.cg_method import solve_cg
from model.methods.dg_method import solve_dg
from model.methods.mixed_method import solve_mixed


def solve_fenics(params: ProblemParams):
    dim = params.dim
    method = params.method

    # 1. Загрузка или генерация сетки
    facet_tags = None
    cell_tags = None
    if params.mesh_file:
        from dolfinx.io import gmsh as gmshio
        mesh_data = gmshio.read_from_msh(params.mesh_file, MPI.COMM_WORLD, rank=0, gdim=dim)
        msh = mesh_data.mesh
        facet_tags = mesh_data.facet_tags
        cell_tags = mesh_data.cell_tags          # NEW
    else:
        if dim == 1:
            top_y = 0.05
            msh = mesh.create_rectangle(
                MPI.COMM_WORLD,
                [np.array([0.0, 0.0]), np.array([1.0, top_y])],
                [64, 1]
            )
        else:
            top_y = 1.0
            msh = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)

        facet_tags = make_facet_tags(msh, top_y)
        for name, bc in params.bcs.items():
            if name in BOUNDARY_TAGS:
                bc.tag = BOUNDARY_TAGS[name]

    # Проверка тегов границ (как было)
    if facet_tags is not None:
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

    # NEW: проверка тегов подобластей, если задан кусочный k
    if params.k_by_subdomain:
        if cell_tags is None:
            raise ValueError(
                "k_by_subdomain задан, но сетка не содержит cell_tags "
                "(нужен .msh с физическими группами для подобластей)."
            )
        existing_cells = set(np.unique(cell_tags.values).tolist())
        missing_k = [
            f"subdomain tag={t}" for t in params.k_by_subdomain
            if t not in existing_cells
        ]
        if missing_k:
            raise ValueError(
                "На сетке нет ячеек с тегами: " + ", ".join(missing_k)
                + f". Доступные теги: {sorted(existing_cells)}"
            )

    # NEW: кусочный k или константа
    if params.k_by_subdomain:
        k = build_k_function(msh, cell_tags, params.k_by_subdomain,
                             k_default=params.k)
    else:
        k = fem.Constant(msh, default_scalar_type(params.k))

    f = fem.Constant(msh, default_scalar_type(params.f))

    frames = []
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
        data = np.vstack([a for _, a in frames])
        anim = (times, data)

    return grid, uh, msh, anim


def _fenics_to_pyvista(u):
    topology, cell_types, geometry = plot.vtk_mesh(u.function_space)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)
    grid.point_data["u"] = u.x.array.real
    return grid