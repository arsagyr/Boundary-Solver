from typing import Optional, Tuple

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem
from dolfinx.fem.petsc import LinearProblem

from model.config import BoundaryCondition
from model.mesh_utils import BOUNDARY_TAGS, dg0_to_p1
from model.methods.base_class import BaseBoundarySolver


def _flux_lift(msh, V_flux_sub, facets, g_value, facet_tags, tag):
    n = ufl.FacetNormal(msh)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    ds_bc = ds(tag) if facet_tags is not None else ds

    r_ = ufl.TestFunction(V_flux_sub)
    g = fem.Constant(msh, default_scalar_type(g_value))

    b = fem.assemble_vector(fem.form(g * ufl.dot(r_, n) * ds_bc))
    d = fem.assemble_vector(fem.form(ufl.dot(r_, n) ** 2 * ds_bc))
    b.scatter_reverse(fem.InsertMode.ADD)
    d.scatter_reverse(fem.InsertMode.ADD)

    g_func = fem.Function(V_flux_sub)
    fdim = msh.topology.dim - 1
    dofs = fem.locate_dofs_topological(V_flux_sub, fdim, facets)

    num_owned = V_flux_sub.dofmap.index_map.size_local
    owned_dofs = dofs[dofs < num_owned]

    g_func.x.array[owned_dofs] = b.array[owned_dofs] / d.array[owned_dofs]
    g_func.x.scatter_forward()
    return g_func


def _to_p1_vec(msh, q_func):
    V = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim,)))
    q = fem.Function(V)
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    a = ufl.inner(u, v) * ufl.dx
    L = ufl.inner(q_func, v) * ufl.dx
    problem = LinearProblem(
        a,
        L,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="proj_q_",
    )
    q.x.array[:] = problem.solve().x.array
    q.x.array[:] *= -1.0
    q.x.scatter_forward()
    return q


class MixedSolver(BaseBoundarySolver):
    """Смешанный метод конечных элементов (RT1 × DG0)."""

    method_name = "mixed"

    def create_function_space(self):
        cell_type = self.msh.basix_cell()
        V_flux = element("RT", cell_type, 1, dtype=default_scalar_type)
        V_pressure = element("DG", cell_type, 0, dtype=default_scalar_type)
        return fem.functionspace(self.msh, mixed_element([V_flux, V_pressure]))

    def assemble_forms(
        self, W
    ) -> Tuple[ufl.Form, ufl.Form, list, Optional[ufl.Form]]:
        tdim = self.msh.topology.dim
        fdim = tdim - 1

        V_flux_sub, _ = W.sub(0).collapse()
        V_pressure_sub, _ = W.sub(1).collapse()

        (q, u) = ufl.TrialFunctions(W)
        (r, v) = ufl.TestFunctions(W)

        kinv = 1.0 / self.k_func
        n = ufl.FacetNormal(self.msh)

        a = (
            ufl.inner(kinv * q, r) * ufl.dx
            + ufl.div(r) * u * ufl.dx
            + ufl.div(q) * v * ufl.dx
        )
        if self.r_func is not None:
            a -= self.r_func * u * v * ufl.dx

        L = -self.f_func * v * ufl.dx

        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=self.facet_tags)

        effective_bcs = dict(self.config.bcs)
        if self.config.dim == 1 and self.config.mesh_file is None:
            for side in ("top", "bottom"):
                effective_bcs[side] = BoundaryCondition(
                    type="neumann", value=0.0, tag=BOUNDARY_TAGS[side]
                )

        bcs = []
        has_neumann = False
        for name, bc in effective_bcs.items():
            ds_bc = ds(bc.tag)

            if bc.type == "dirichlet":
                g = fem.Constant(self.msh, default_scalar_type(bc.value))
                L += g * ufl.dot(r, n) * ds_bc

            elif bc.type == "neumann":
                has_neumann = True
                facets = self.facet_tags.find(bc.tag)
                if abs(bc.value) < 1e-12:
                    g_func = fem.Function(V_flux_sub)
                else:
                    g_func = _flux_lift(
                        self.msh, V_flux_sub, facets, bc.value, self.facet_tags, bc.tag
                    )
                dofs = fem.locate_dofs_topological((W.sub(0), V_flux_sub), fdim, facets)
                bcs.append(fem.dirichletbc(g_func, dofs, W.sub(0)))

            elif bc.type == "robin":
                h = fem.Constant(self.msh, default_scalar_type(bc.h))
                u_inf = fem.Constant(self.msh, default_scalar_type(bc.value))
                a += (1.0 / h) * ufl.dot(q, n) * ufl.dot(r, n) * ds_bc
                L += u_inf * ufl.dot(r, n) * ds_bc

        is_pure_diffusion = (
            self.config.equation_type != "reaction" or abs(self.config.r) < 1e-14
        )
        if not has_neumann and is_pure_diffusion and self.config.pin_pressure:
            cells = np.array([0], dtype=np.int32)
            dofs_p = fem.locate_dofs_topological((W.sub(1), V_pressure_sub), tdim, cells)
            bcs.append(fem.dirichletbc(fem.Function(V_pressure_sub), dofs_p, W.sub(1)))

        return a, L, bcs, None

    def postprocess(self, uh) -> Tuple[fem.Function, Optional[fem.Function]]:
        u_dg = uh.sub(1).collapse()
        q_rt = uh.sub(0).collapse()
        u_vis = dg0_to_p1(self.msh, u_dg)
        q_vis = _to_p1_vec(self.msh, q_rt)
        return u_vis, q_vis
