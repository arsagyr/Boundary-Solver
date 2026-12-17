from dataclasses import dataclass, field
from typing import Dict, Optional

@dataclass
class BoundaryCondition:
    type: str       # 'dirichlet', 'neumann', 'robin'
    value: float
    h: float = 1.0
    tag: int = 1

@dataclass
class ProblemParams:
    dim: int = 2
    method: str = 'cg'
    k: float = 1.0
    f: float = 6.0
    r: float = 0.0
    equation_type: str = 'diffusion'
    bcs: Dict[str, BoundaryCondition] = field(default_factory=dict)
    mesh_file: Optional[str] = None

    # NEW: кусочный коэффициент k по тегам подобластей (cell_tags).
    # Если пусто — используется скаляр k на всей области.
    k_by_subdomain: Dict[int, float] = field(default_factory=dict)

    # NEW: теги подобластей (из .msh). Нужны, чтобы solver знал,
    # какие теги искать в cell_tags.
    subdomain_tags: Dict[str, int] = field(default_factory=dict)

    is_transient: bool = False
    c: float = 1.0
    dt: float = 0.01
    T: float = 1.0