from dataclasses import dataclass, field
from typing import Dict, Optional, Union


# ---------- коэффициенты ----------

@dataclass
class PiecewiseCoefficient:
    """Кусочный коэффициент по cell_tags: {tag: value}."""
    by_subdomain: Dict[int, float] = field(default_factory=dict)
    default: float = 1.0

    def is_empty(self) -> bool:
        return len(self.by_subdomain) == 0

    def to_float(self) -> float:
        return float(self.default)


Coefficient = Union[float, PiecewiseCoefficient]


# ---------- граничные условия ----------

@dataclass
class BoundaryCondition:
    type: str                      # 'dirichlet' | 'neumann' | 'robin'
    value: float = 0.0             # g, q или u_inf
    h: float = 1.0                 # только для robin
    tag: int = 1                   # тег границы в facet_tags


# ---------- время ----------

@dataclass
class TimeConfig:
    is_transient: bool = False
    c: Coefficient = 1.0           # число или PiecewiseCoefficient
    dt: float = 0.01
    T: float = 1.0
    scheme: str = "implicit_euler"
    u0: float = 0.0                # начальное условие


# ---------- решатель ----------

@dataclass
class SolverConfig:
    ksp_type: str = "preonly"
    pc_type: str = "lu"
    mat_solver: str = "petsc"      # 'petsc' | 'mumps'
    icntl_24: int = 0              # detect null pivots (Mixed)
    icntl_14: int = 0              # working memory (Mixed)
    # ВАЖНО: icntl_25 не задаём — вызывает INFOG(1)=-36 в MUMPS


# ---------- общая конфигурация ----------

@dataclass
class ProblemConfig:
    dim: int = 2
    method: str = "cg"             # 'cg' | 'dg' | 'mixed'
    k: Coefficient = 1.0
    f: float = 0.0
    r: float = 0.0
    equation_type: str = "diffusion"   # 'diffusion' | 'reaction'
    bcs: Dict[str, BoundaryCondition] = field(default_factory=dict)
    mesh_file: Optional[str] = None
    time: TimeConfig = field(default_factory=TimeConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    pin_pressure: bool = True          # Mixed: закрепить u при отсутствии Neumann
