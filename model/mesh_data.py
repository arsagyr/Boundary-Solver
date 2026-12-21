from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from dolfinx import mesh
from mpi4py import MPI

from model.config import ProblemConfig
from model.mesh_utils import BOUNDARY_TAGS, load_msh, make_facet_tags


@dataclass
class MeshData:
    msh: mesh.Mesh
    cell_tags: Optional[mesh.MeshTags] = None
    facet_tags: Optional[mesh.MeshTags] = None
    vertex_tags: Optional[mesh.MeshTags] = None
    dim: int = 2

    def available_cell_tags(self) -> List[int]:
        if self.cell_tags is None:
            return []
        return sorted(set(self.cell_tags.values.tolist()))

    def available_facet_tags(self) -> List[int]:
        if self.facet_tags is None:
            return []
        return sorted(set(self.facet_tags.values.tolist()))


def load_or_generate_mesh(config: ProblemConfig, nx: Optional[int] = None, ny: Optional[int] = None) -> MeshData:
    """Загружает .msh или генерирует стандартную сетку на основе ProblemConfig."""
    dim = config.dim
    if config.mesh_file:
        msh, cell_tags, facet_tags = load_msh(config.mesh_file, gdim=dim)
        return MeshData(msh=msh, cell_tags=cell_tags, facet_tags=facet_tags, dim=dim)

    if dim == 1:
        top_y = 0.05
        n_x = nx if nx is not None else 64
        msh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [np.array([0.0, 0.0]), np.array([1.0, top_y])],
            [n_x, 1],
        )
    else:
        top_y = 1.0
        n_x = nx if nx is not None else 32
        n_y = ny if ny is not None else 32
        msh = mesh.create_unit_square(MPI.COMM_WORLD, n_x, n_y)

    facet_tags = make_facet_tags(msh, top_y)

    # Для стандартной сетки переназначаем теги границ по именам сторон
    for name, bc in config.bcs.items():
        if name in BOUNDARY_TAGS:
            bc.tag = BOUNDARY_TAGS[name]

    return MeshData(msh=msh, cell_tags=None, facet_tags=facet_tags, dim=dim)
