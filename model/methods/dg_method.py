from typing import Optional, Tuple

import ufl
from dolfinx import default_scalar_type, fem

from model.mesh_utils import dg0_to_p1
from model.methods.base_class import BaseBoundarySolver


class DGSolver(BaseBoundarySolver):
    """Разрывный метод Галёркина (DG0, схема TPFA)."""

    method_name = "dg"

    def create_function_space(self):
        return fem.functionspace(self.msh, ("DG", 0))

    def assemble_forms(
        self, V
    ) -> Tuple[ufl.Form, ufl.Form, list, Optional[ufl.Form]]:
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)

        vol = ufl.CellVolume(self.msh)
        area = ufl.FacetArea(self.msh)

        A_f = area("+")
        d_plus = 2.0 * vol("+") / (3.0 * A_f)
        d_minus = 2.0 * vol("-") / (3.0 * A_f)
        T_int = 1.0 / (d_plus / self.k_func("+") + d_minus / self.k_func("-"))

        a = T_int * (u("+") - u("-")) * (v("+") - v("-")) * ufl.dS
        L = self.f_func * v * ufl.dx

        if self.r_func is not None:
            a += self.r_func * u * v * ufl.dx

        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=self.facet_tags)
        d_bnd = 2.0 * vol / (3.0 * area)

        for name, bc in self.config.bcs.items():
            if self.config.dim == 1 and self.config.mesh_file is None and name in ("top", "bottom"):
                continue

            if bc.type == "dirichlet":
                g = fem.Constant(self.msh, default_scalar_type(bc.value))
                a += (self.k_func / d_bnd) * u * v * ds(bc.tag)
                L += (self.k_func / d_bnd) * g * v * ds(bc.tag)

            elif bc.type == "neumann":
                q_val = fem.Constant(self.msh, default_scalar_type(bc.value))
                L += q_val * v * ds(bc.tag)

            elif bc.type == "robin":
                h = fem.Constant(self.msh, default_scalar_type(bc.h))
                g = fem.Constant(self.msh, default_scalar_type(bc.value))
                h_eff = 1.0 / (d_bnd / self.k_func + 1.0 / h)
                a += h_eff * u * v * ds(bc.tag)
                L += h_eff * g * v * ds(bc.tag)

        M = self.c_func * u * v * ufl.dx if self.c_func is not None else None
        return a, L, [], M

    def postprocess(self, uh) -> Tuple[fem.Function, Optional[fem.Function]]:
        return dg0_to_p1(self.msh, uh), None
