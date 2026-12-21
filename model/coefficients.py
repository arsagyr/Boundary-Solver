import numpy as np
from dolfinx import default_scalar_type, fem

from model.config import Coefficient, PiecewiseCoefficient
from model.mesh_data import MeshData
from model.mesh_utils import build_k_function


def build_coefficient(mesh_data: MeshData, coef: Coefficient, default: float = 0.0):
    """
    Превращает Coefficient (число, PiecewiseCoefficient, callable или UFL/Function)
    в объект DOLFINx для использования в вариационных формах.
    """
    msh = mesh_data.msh

    if coef is None:
        return fem.Constant(msh, default_scalar_type(float(default)))

    if isinstance(coef, (int, float, np.integer, np.floating)):
        return fem.Constant(msh, default_scalar_type(float(coef)))

    if isinstance(coef, PiecewiseCoefficient):
        if coef.is_empty() or mesh_data.cell_tags is None:
            return fem.Constant(msh, default_scalar_type(float(coef.default)))
        return build_k_function(
            msh, mesh_data.cell_tags, coef.by_subdomain, coef.default
        )

    if callable(coef) and not hasattr(coef, "ufl_shape"):
        # Аналитическая функция координат f(x), интерполируем в CG1
        V = fem.functionspace(msh, ("Lagrange", 1))
        fn = fem.Function(V)
        fn.interpolate(coef)
        fn.x.scatter_forward()
        return fn

    # Уже fem.Function, fem.Constant или UFL-выражение
    return coef
