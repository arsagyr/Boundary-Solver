import numpy as np
from dolfinx import fem, mesh
import ufl

BOUNDARY_TAGS = {"left": 1, "right": 2, "top": 3, "bottom": 4}


def make_facet_tags(msh, top_y=1.0):
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, msh.topology.dim)
    markers = {
        1: lambda x: np.isclose(x[0], 0.0),
        2: lambda x: np.isclose(x[0], 1.0),
        4: lambda x: np.isclose(x[1], 0.0),
        3: lambda x: np.isclose(x[1], top_y),
    }
    idx, vals = [], []
    for tag, marker in markers.items():
        facets = mesh.locate_entities_boundary(msh, fdim, marker)
        idx.append(facets)
        vals.append(np.full(len(facets), tag, dtype=np.int32))
    idx = np.hstack(idx).astype(np.int32)
    vals = np.hstack(vals).astype(np.int32)
    order = np.argsort(idx)
    return mesh.meshtags(msh, fdim, idx[order], vals[order])


def load_msh(path, gdim=2):
    from dolfinx.io import gmsh as gmshio
    from mpi4py import MPI
    mesh_data = gmshio.read_from_msh(path, MPI.COMM_WORLD, rank=0, gdim=gdim)
    return mesh_data.mesh, mesh_data.cell_tags, mesh_data.facet_tags


def build_k_function(msh, cell_tags, k_by_subdomain, k_default=1.0):
    from dolfinx import fem, default_scalar_type
    Vk = fem.functionspace(msh, ("DG", 0))
    k_func = fem.Function(Vk)
    k_func.x.array[:] = float(k_default)
    if cell_tags is not None and k_by_subdomain:
        tdim = msh.topology.dim
        for tag, val in k_by_subdomain.items():
            cells = cell_tags.find(tag).astype(np.int32)
            if len(cells) == 0:
                continue
            dofs = fem.locate_dofs_topological(Vk, tdim, cells)
            k_func.x.array[dofs] = float(val)
    return k_func


def dg0_to_p1(msh, u_dg):
    V1 = fem.functionspace(msh, ("Lagrange", 1))
    w = ufl.TestFunction(V1)
    num = fem.assemble_vector(fem.form(u_dg * w * ufl.dx)).array
    den = fem.assemble_vector(fem.form(w * ufl.dx)).array
    u1 = fem.Function(V1)
    u1.x.array[:] = num / den
    return u1