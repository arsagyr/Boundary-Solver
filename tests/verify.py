"""
Верификация решателя Boundary-Solver на аналитических решениях.

Запуск:  python tests/verify.py
Требует: fenics-dolfinx, mpi4py, numpy, pyvista (уже в окружении проекта).

Проверки:
  1. Проверка иерархии классов и фабрики create_solver
  2. 1D, CG1, Дирихле, линейное решение u=x                 (точно)
  3. 2D, все методы (CG/DG/Mixed), u≡1 при f=0, Дирихле=1    (точно)
  4. 1D, Robin, сравнение с h*u_inf*x/(k+h)                 (точно)
  5. Сходимость CG1 по h на 1D (решение точно в узлах)
  6. Кросс-валидация CG / DG / Mixed на гладкой 2D-задаче (диффузия)
  7. Кросс-валидация CG / DG / Mixed (уравнение диффузии-реакции)
  8. Нестационар (CG и DG): f=0, u0=0 => решение остаётся нулём
  9. Нестационар (CG и DG): выход на стационар при большом T
 10. Стандартная сетка: перезапись тега по имени стороны
 11. Экспорт Mixed (RT1 × DG0) в VTU и XDMF+H5
"""

import sys
import traceback
from pathlib import Path
import numpy as np

from model.config import (
    BoundaryCondition,
    ProblemConfig,
    SolverConfig,
    TimeConfig,
)
from model.mesh_data import load_or_generate_mesh
from model.methods.base_class import BaseBoundarySolver, create_solver
from model.methods.cg_method import CGSolver
from model.methods.dg_method import DGSolver
from model.methods.mixed_method import MixedSolver
from model.solver import solve_problem


# ---------- утилиты ----------

PASS, FAIL = "PASS", "FAIL"
results = []  # (name, status, detail)


def record(name, ok, detail=""):
    status = PASS if ok else FAIL
    results.append((name, status, detail))
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))


def run_safe(name, fn):
    try:
        fn()
    except Exception as e:
        record(name, False, f"исключение: {e.__class__.__name__}: {e}")
        traceback.print_exc()


def max_abs_err(grid, exact_fn):
    """Максимальная ошибка в вершинах сетки по аналитической функции."""
    pts = grid.points
    u_num = np.asarray(grid.point_data["u"])
    u_ex = exact_fn(pts)
    return float(np.max(np.abs(u_num - u_ex)))


def bcs_dirichlet(value_by_side):
    return {
        name: BoundaryCondition(type="dirichlet", value=v, tag=t)
        for name, (v, t) in value_by_side.items()
    }


def _solver_cfg(method: str) -> SolverConfig:
    return SolverConfig(
        mat_solver="mumps" if method == "mixed" else "petsc",
        icntl_24=1 if method == "mixed" else 0,
        icntl_14=80 if method == "mixed" else 0,
    )


# ---------- 1. Проверка иерархии классов ----------

def test_class_hierarchy():
    cfg_base = ProblemConfig(dim=2, method="cg")
    mdata = load_or_generate_mesh(cfg_base)

    expected_map = {
        "cg": CGSolver,
        "dg": DGSolver,
        "mixed": MixedSolver,
    }
    for m_name, expected_cls in expected_map.items():
        cfg = ProblemConfig(dim=2, method=m_name, solver=_solver_cfg(m_name))
        solver = create_solver(mdata, cfg)
        if not isinstance(solver, expected_cls) or not isinstance(solver, BaseBoundarySolver):
            record(
                "Иерархия классов (BaseBoundarySolver)",
                False,
                f"для '{m_name}' получен {type(solver).__name__}",
            )
            return

    record("Иерархия классов (BaseBoundarySolver -> CG/DG/Mixed)", True)


# ---------- 2. 1D линейное решение ----------

def test_1d_linear():
    # -k u'' = 0, u(0)=0, u(1)=1  =>  u(x)=x
    cfg = ProblemConfig(
        dim=1,
        method="cg",
        k=1.0,
        f=0.0,
        bcs=bcs_dirichlet({"left": (0.0, 1), "right": (1.0, 2)}),
    )
    res = solve_problem(cfg)
    err = max_abs_err(res.grid, lambda p: p[:, 0])
    record("1D CG1: u=x, Дирихле", err < 1e-10, f"max|err|={err:.2e}")


# ---------- 3. 2D константа ----------

def _constant_test(method):
    # u ≡ 1 при f=0 и Дирихле=1 на всех границах
    cfg = ProblemConfig(
        dim=2,
        method=method,
        k=1.0,
        f=0.0,
        bcs=bcs_dirichlet({
            "left": (1.0, 1),
            "right": (1.0, 2),
            "top": (1.0, 3),
            "bottom": (1.0, 4),
        }),
        solver=_solver_cfg(method),
    )
    res = solve_problem(cfg)
    u = np.asarray(res.grid.point_data["u"])
    err = float(np.max(np.abs(u - 1.0)))
    record(f"2D {method.upper()}: u≡1, Дирихле=1", err < 1e-8, f"max|err|={err:.2e}")


def test_2d_constant_cg():
    _constant_test("cg")


def test_2d_constant_dg():
    _constant_test("dg")


def test_2d_constant_mixed():
    _constant_test("mixed")


# ---------- 4. 1D Robin ----------

def test_1d_robin():
    # -k u''=0, u(0)=0, -k u'(1)=h(u(1)-u_inf)
    # => u(x) = h*u_inf*x/(k+h)
    k, h, uinf = 1.0, 2.0, 5.0
    cfg = ProblemConfig(
        dim=1,
        method="cg",
        k=k,
        f=0.0,
        bcs={
            "left": BoundaryCondition("dirichlet", 0.0, tag=1),
            "right": BoundaryCondition("robin", uinf, h=h, tag=2),
        },
    )
    res = solve_problem(cfg)
    denom = k + h
    exact = lambda p: h * uinf * p[:, 0] / denom
    err = max_abs_err(res.grid, exact)
    record("1D CG1: Robin, аналитика", err < 1e-8, f"max|err|={err:.2e}")


# ---------- 5. Сходимость CG1 ----------

def _solve_1d_conv(n):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    from model.mesh_data import MeshData
    from model.mesh_utils import make_facet_tags

    top_y = 0.05
    msh = dmesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([1.0, top_y])],
        [n, 1],
    )
    tags = make_facet_tags(msh, top_y)
    mesh_data = MeshData(msh=msh, cell_tags=None, facet_tags=tags, dim=1)

    cfg = ProblemConfig(
        dim=1,
        method="cg",
        k=1.0,
        f=1.0,
        bcs=bcs_dirichlet({"left": (0.0, 1), "right": (1.0, 2)}),
    )
    solver = CGSolver(mesh_data, cfg)
    return solver.solve().grid


def test_cg_convergence():
    """В 1D CG1 с постоянным f решение точно в узлах (суперсходимость)."""
    exact = lambda p: p[:, 0] * (1.0 - p[:, 0]) / 2.0
    errs = [max_abs_err(_solve_1d_conv(n), exact) for n in (8, 16, 32, 64, 128)]
    record(
        "CG1: решение точно в узлах (1D, f=const)",
        max(errs) < 1e-10,
        f"max err={max(errs):.2e}",
    )


# ---------- 6. Кросс-валидация (диффузия) ----------

def _smooth_2d(method, eq_type="diffusion", r=0.0):
    cfg = ProblemConfig(
        dim=2,
        method=method,
        k=1.0,
        f=1.0 if eq_type == "reaction" else 0.0,
        r=r,
        equation_type=eq_type,
        bcs={
            "left": BoundaryCondition("dirichlet", 0.0, tag=1),
            "right": BoundaryCondition("dirichlet", 1.0, tag=2),
            "top": BoundaryCondition("neumann", 0.0, tag=3),
            "bottom": BoundaryCondition("neumann", 0.0, tag=4),
        },
        solver=_solver_cfg(method),
    )
    return solve_problem(cfg).grid


def test_cross_validation():
    grids = {m: _smooth_2d(m) for m in ("cg", "dg", "mixed")}
    ints = {m: float(np.mean(g.point_data["u"])) for m, g in grids.items()}
    ref = ints["cg"]
    ok = abs(ints["mixed"] - ref) < 1e-3 and abs(ints["dg"] - ref) < 1e-2
    detail = (
        f"mean(u): cg={ints['cg']:.6f}, dg={ints['dg']:.6f}, "
        f"mixed={ints['mixed']:.6f}"
    )
    record("Кросс-валидация CG/DG/Mixed (диффузия)", ok, detail)


# ---------- 7. Кросс-валидация (диффузия-реакция) ----------

def test_reaction_cross_validation():
    grids = {m: _smooth_2d(m, eq_type="reaction", r=2.0) for m in ("cg", "dg", "mixed")}
    ints = {m: float(np.mean(g.point_data["u"])) for m, g in grids.items()}
    ref = ints["cg"]
    ok = abs(ints["mixed"] - ref) < 2e-3 and abs(ints["dg"] - ref) < 2e-2
    detail = (
        f"mean(u): cg={ints['cg']:.6f}, dg={ints['dg']:.6f}, "
        f"mixed={ints['mixed']:.6f}"
    )
    record("Кросс-валидация CG/DG/Mixed (реакция r=2)", ok, detail)


# ---------- 8. Нестационар: нулевое остаётся нулём ----------

def _test_transient_zero(method):
    cfg = ProblemConfig(
        dim=2,
        method=method,
        k=1.0,
        f=0.0,
        bcs=bcs_dirichlet({
            "left": (0.0, 1),
            "right": (0.0, 2),
            "top": (0.0, 3),
            "bottom": (0.0, 4),
        }),
        time=TimeConfig(is_transient=True, c=1.0, dt=0.1, T=1.0, u0=0.0),
    )
    res = solve_problem(cfg)
    u = np.asarray(res.grid.point_data["u"])
    err = float(np.max(np.abs(u)))
    record(
        f"Нестационар {method.upper()}: f=0, u0=0 => u≡0",
        err < 1e-12,
        f"max|u|={err:.2e}",
    )


def test_transient_zero():
    _test_transient_zero("cg")
    _test_transient_zero("dg")


# ---------- 9. Нестационар: выход на стационар ----------

def _test_transient_to_steady(method):
    bcs = bcs_dirichlet({
        "left": (0.0, 1),
        "right": (0.0, 2),
        "top": (0.0, 3),
        "bottom": (0.0, 4),
    })
    steady = ProblemConfig(dim=2, method=method, k=1.0, f=6.0, bcs=bcs)
    trans = ProblemConfig(
        dim=2,
        method=method,
        k=1.0,
        f=6.0,
        bcs=bcs,
        time=TimeConfig(is_transient=True, c=1.0, dt=0.05, T=5.0, u0=0.0),
    )
    g_s = solve_problem(steady).grid
    g_t = solve_problem(trans).grid
    diff = float(np.max(np.abs(
        np.asarray(g_s.point_data["u"]) - np.asarray(g_t.point_data["u"])
    )))
    record(
        f"Нестационар {method.upper()} сходится к стационару (T=5)",
        diff < 5e-2,
        f"max|u_steady - u_transient|={diff:.2e}",
    )


def test_transient_to_steady():
    _test_transient_to_steady("cg")
    _test_transient_to_steady("dg")


# ---------- 10. Несуществующий тег ----------

def test_bad_tag():
    cfg = ProblemConfig(
        dim=2,
        method="cg",
        k=1.0,
        f=0.0,
        bcs={"left": BoundaryCondition("dirichlet", 0.0, tag=999)},
    )
    try:
        solve_problem(cfg)
    except Exception as e:
        record(
            "Стандартная сетка: перезапись тега",
        False,
        f"неожиданное {type(e).name}: {e}",
        )
    return
    ok = cfg.bcs["left"].tag == 1
    record(
        "Стандартная сетка: перезапись тега (by design)",
        ok,
        f"tag={cfg.bcs['left'].tag}",
    )
 

def test_mixed_export():
    from model.io_utils import save_solution, save_solution_to_temp, move_temp_to_results
    cfg = ProblemConfig(
        dim=2,
        method="mixed",
        k=1.0,
        f=0.0,
        bcs={
        "left": BoundaryCondition("dirichlet", 0.0, tag=1),
        "right": BoundaryCondition("dirichlet", 1.0, tag=2),
        "top": BoundaryCondition("neumann", 0.0, tag=3),
        "bottom": BoundaryCondition("neumann", 0.0, tag=4),
        },
        solver=_solver_cfg("mixed"),
    )
    res = solve_problem(cfg)
    vtu_path = save_solution(res, cfg, fmt="vtu")
    tmp_xdmf = save_solution_to_temp(res, method="mixed")
    xdmf_path = move_temp_to_results(tmp_xdmf, cfg)
    h5_path = xdmf_path.with_suffix(".h5")
    ok = vtu_path.exists() and xdmf_path.exists() and h5_path.exists()
    detail = f"vtu={vtu_path.name}, xdmf={xdmf_path.name}, h5={h5_path.exists()}"
    for p in (vtu_path, xdmf_path, h5_path):
        Path(p).unlink(missing_ok=True)
    record("Экспорт Mixed в VTU и XDMF+H5", ok, detail)