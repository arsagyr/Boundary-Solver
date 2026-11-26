from dataclasses import dataclass, field
from typing import Dict

@dataclass
class BoundaryCondition:
    type: str  # 'dirichlet', 'neumann', 'robin'
    value: float
    h: float = 1.0

@dataclass
class ProblemParams:
    dim: int = 2
    method: str = 'cg'
    k: float = 1.0
    f: float = 6.0
    bcs: Dict[str, BoundaryCondition] = field(default_factory=dict)