import numpy as np
from dolfinx import fem, mesh
import ufl
 
# Единые теги границ для сгенерированных сеток
BOUNDARY_TAGS = {"left": 1, "right": 2, "top": 3, "bottom": 4}
 
 
def make_facet_tags(msh, top_y=1.0):
    """
    MeshTags граней для прямоугольной области [0,1] x [0,top_y].
    Теги берутся из BOUNDARY_TAGS.
    """
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, msh.topology.dim)
 
    markers = {
        BOUNDARY_TAGS["left"]: lambda x: np.isclose(x[0], 0.0),
        BOUNDARY_TAGS["right"]: lambda x: np.isclose(x[0], 1.0),
        BOUNDARY_TAGS["bottom"]: lambda x: np.isclose(x[1], 0.0),
        BOUNDARY_TAGS["top"]: lambda x: np.isclose(x[1], top_y),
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
 
 
def dg0_to_p1(msh, u_dg):
    """
    Сглаживание DG0 -> P1: значение в вершине = среднее по площади соседних ячеек.
    Без выбросов, в отличие от interpolate (берёт одну произвольную ячейку).
    Реализация для последовательного запуска.
    """
    V1 = fem.functionspace(msh, ("Lagrange", 1))
    w = ufl.TestFunction(V1)
    num = fem.assemble_vector(fem.form(u_dg * w * ufl.dx)).array
    den = fem.assemble_vector(fem.form(w * ufl.dx)).array
 
    u1 = fem.Function(V1)
    u1.x.array[:] = num / den
    return u1
 