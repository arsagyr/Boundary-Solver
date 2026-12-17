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
 
def build_k_function(msh, cell_tags, k_by_subdomain, k_default=1.0):
    """
    DG0-функция k(x): k_default на всей области,
    значение из k_by_subdomain[tag] на ячейках с этим cell_tag.
    """
    from dolfinx import fem, default_scalar_type
    Vk = fem.functionspace(msh, ("DG", 0))
    k_func = fem.Function(Vk)
    k_func.x.array[:] = float(k_default)

    if cell_tags is not None and k_by_subdomain:
        tdim = msh.topology.dim
        # В DG0 один DOF на ячейку; берём локальные индексы ячеек
        for tag, val in k_by_subdomain.items():
            cells = cell_tags.find(tag).astype(np.int32)
            if len(cells) == 0:
                continue
            # locate_dofs_topological для DG0 возвращает индексы DOF,
            # совпадающие с индексами ячеек (1:1), но надёжнее — через функцию:
            dofs = fem.locate_dofs_topological(Vk, tdim, cells)
            k_func.x.array[dofs] = float(val)
    return k_func