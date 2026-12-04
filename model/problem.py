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
    method: str = 'cg'           # 'cg', 'dg', 'mixed'
    k: float = 1.0
    f: float = 6.0
    r: float = 0.0
    equation_type: str = 'diffusion' # 'diffusion', 'reaction'
    bcs: Dict[str, BoundaryCondition] = field(default_factory=dict)
    mesh_file: Optional[str] = None
    
    # Поля для нестационарной задачи
    is_transient: bool = False
    c: float = 1.0
    dt: float = 0.01
    T: float = 1.0