from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pyvista as pv
import ufl
from dolfinx import fem, plot
from dolfinx.fem.petsc import LinearProblem

from model.coefficients import build_coefficient
from model.config import ProblemConfig
from model.mesh_data import MeshData


@dataclass
class SolveResult:
    grid: pv.UnstructuredGrid
    uh: Any
    mesh_data: Optional[MeshData]
    q_vis: Optional[Any] = None      # P1-вектор потока для Mixed
    u_vis_fn: Optional[Any] = None   # P1-скаляр для записи DG/Mixed в XDMF
    anim: Optional[tuple] = None     # (times, data) для нестационара


def fenics_to_pyvista(u: fem.Function) -> pv.UnstructuredGrid:
    topology, cell_types, geometry = plot.vtk_mesh(u.function_space)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)
    grid.point_data["u"] = u.x.array.real
    return grid


class BaseBoundarySolver(ABC):
    """Базовый абстрактный класс для решателей краевых задач."""

    method_name: str = "base"

    def __init__(self, mesh_data: MeshData, config: ProblemConfig):
        self.mesh_data = mesh_data
        self.config = config
        self.msh = mesh_data.msh
        self.facet_tags = mesh_data.facet_tags

        if self.facet_tags is None:
            raise ValueError(f"{self.method_name}: требуются теги границ (facet_tags).")

        self.k_func = build_coefficient(mesh_data, config.k)
        self.f_func = build_coefficient(mesh_data, config.f)
        self.r_func = (
            build_coefficient(mesh_data, config.r)
            if config.equation_type == "reaction"
            else None
        )
        self.c_func = (
            build_coefficient(mesh_data, config.time.c)
            if config.time.is_transient
            else None
        )

    def build_petsc_options(self) -> dict:
        opts = {
            "ksp_type": self.config.solver.ksp_type,
            "pc_type": self.config.solver.pc_type,
            "ksp_error_if_not_converged": True,
        }
        if self.config.solver.mat_solver != "petsc":
            opts["pc_factor_mat_solver_type"] = self.config.solver.mat_solver
        if self.config.solver.mat_solver == "mumps":
            opts["mat_mumps_icntl_24"] = self.config.solver.icntl_24
            opts["mat_mumps_icntl_14"] = self.config.solver.icntl_14
        return opts

    @abstractmethod
    def create_function_space(self):
        """Создаёт функциональное пространство V (или смешанное W)."""

    @abstractmethod
    def assemble_forms(
        self, V
    ) -> Tuple[ufl.Form, ufl.Form, list, Optional[ufl.Form]]:
        """Возвращает (a, L, bcs, M), где M — матрица масс для нестационара."""

    @abstractmethod
    def postprocess(self, uh) -> Tuple[fem.Function, Optional[fem.Function]]:
        """Возвращает (u_vis, q_vis) в пространстве P1."""

    def solve(self) -> SolveResult:
        tdim = self.msh.topology.dim
        self.msh.topology.create_connectivity(tdim - 1, tdim)

        V = self.create_function_space()
        a, L, bcs, M = self.assemble_forms(V)
        petsc_opts = self.build_petsc_options()

        if self.config.time.is_transient:
            if M is None:
                raise NotImplementedError(
                    f"Метод '{self.method_name}' не поддерживает нестационарный режим."
                )
            return self._solve_transient(V, a, L, bcs, M, petsc_opts)

        problem = LinearProblem(
            a,
            L,
            bcs=bcs,
            petsc_options=petsc_opts,
            petsc_options_prefix=f"{self.method_name}_static_",
        )
        uh = problem.solve()
        u_vis, q_vis = self.postprocess(uh)
        grid = fenics_to_pyvista(u_vis)

        return SolveResult(
            grid=grid,
            uh=uh,
            mesh_data=self.mesh_data,
            q_vis=q_vis,
            u_vis_fn=u_vis,
        )

    def _solve_transient(self, V, a, L, bcs, M, petsc_opts) -> SolveResult:
        u_n = fem.Function(V)
        u_n.x.array[:] = float(self.config.time.u0)

        dt = self.config.time.dt
        lhs = M + dt * a
        rhs = ufl.action(M, u_n) + dt * L

        problem = LinearProblem(
            lhs,
            rhs,
            bcs=bcs,
            petsc_options=petsc_opts,
            petsc_options_prefix=f"{self.method_name}_transient_",
        )

        num_steps = max(1, int(round(self.config.time.T / dt)))
        stride = max(1, num_steps // 100)

        u_vis_0, _ = self.postprocess(u_n)
        frames = [(0.0, u_vis_0.x.array.real.copy())]

        for step in range(1, num_steps + 1):
            uh = problem.solve()
            u_n.x.array[:] = uh.x.array
            u_n.x.scatter_forward()
            if step % stride == 0 or step == num_steps:
                u_vis_step, _ = self.postprocess(u_n)
                frames.append((step * dt, u_vis_step.x.array.real.copy()))

        times = np.array([t for t, _ in frames])
        data = np.vstack([arr for _, arr in frames])
        u_vis_final, q_vis_final = self.postprocess(u_n)
        grid = fenics_to_pyvista(u_vis_final)

        return SolveResult(
            grid=grid,
            uh=u_n,
            mesh_data=self.mesh_data,
            q_vis=q_vis_final,
            u_vis_fn=u_vis_final,
            anim=(times, data) if len(frames) > 1 else None,
        )


def create_solver(mesh_data: MeshData, config: ProblemConfig) -> BaseBoundarySolver:
    from model.methods.cg_method import CGSolver
    from model.methods.dg_method import DGSolver
    from model.methods.mixed_method import MixedSolver

    solvers = {
        "cg": CGSolver,
        "dg": DGSolver,
        "mixed": MixedSolver,
    }
    cls = solvers.get(config.method)
    if cls is None:
        raise ValueError(f"Неизвестный метод: {config.method}")
    return cls(mesh_data, config)
