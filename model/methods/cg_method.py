from typing import Optional, Tuple

import ufl
from dolfinx import default_scalar_type, fem

from model.methods.base_class import BaseBoundarySolver


class CGSolver(BaseBoundarySolver):
    """Непрерывный метод Галёркина (CG1)."""

    method_name = "cg"

    def create_function_space(self):
        return fem.functionspace(self.msh, ("Lagrange", 1))

    def assemble_forms(
        self, V
    ) -> Tuple[ufl.Form, ufl.Form, list, Optional[ufl.Form]]:
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)

        a = self.k_func * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = self.f_func * v * ufl.dx

        if self.r_func is not None:
            a += self.r_func * u * v * ufl.dx

        bcs = []
        fdim = self.msh.topology.dim - 1
        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=self.facet_tags)

        for name, bc in self.config.bcs.items():
            if self.config.dim == 1 and self.config.mesh_file is None and name in ("top", "bottom"):
                continue

            if bc.type == "dirichlet":
                facets = self.facet_tags.find(bc.tag)
                dofs = fem.locate_dofs_topological(V, fdim, facets)
                bcs.append(fem.dirichletbc(default_scalar_type(bc.value), dofs, V))

            elif bc.type == "neumann":
                q_val = fem.Constant(self.msh, default_scalar_type(bc.value))
                L += q_val * v * ds(bc.tag)

            elif bc.type == "robin":
                h_val = fem.Constant(self.msh, default_scalar_type(bc.h))
                g_val = fem.Constant(self.msh, default_scalar_type(bc.value))
                a += h_val * u * v * ds(bc.tag)
                L += h_val * g_val * v * ds(bc.tag)

        M = self.c_func * u * v * ufl.dx if self.c_func is not None else None
        return a, L, bcs, M

    def postprocess(self, uh) -> Tuple[fem.Function, Optional[fem.Function]]:
        return uh, None
