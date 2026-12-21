from model.config import ProblemConfig
from model.mesh_data import load_or_generate_mesh
from model.methods.base_class import SolveResult, create_solver


def solve_problem(config: ProblemConfig) -> SolveResult:
    mesh_data = load_or_generate_mesh(config)
    solver = create_solver(mesh_data, config)
    return solver.solve()
