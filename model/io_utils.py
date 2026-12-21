import shutil
import tempfile
import time
from pathlib import Path

from model.config import ProblemConfig
from model.methods.base_class import SolveResult

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def _stamp(config: ProblemConfig) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return f"sol_{config.dim}D_{config.method}_{ts}"


def _write_xdmf_file(path: Path, result: SolveResult, method: str) -> None:
    from mpi4py import MPI
    from dolfinx.io import XDMFFile

    msh = result.mesh_data.msh
    with XDMFFile(MPI.COMM_WORLD, str(path), "w") as f:
        f.write_mesh(msh)
        if method == "mixed":
            u_out = result.u_vis_fn
            u_out.name = "u"
            f.write_function(u_out)

            if result.q_vis is not None:
                q_out = result.q_vis
                q_out.name = "q"
                f.write_function(q_out)
        elif method == "dg":
            u_out = result.u_vis_fn if result.u_vis_fn is not None else result.uh
            u_out.name = "u"
            f.write_function(u_out)
        else:
            uh = result.uh
            uh.name = "u"
            f.write_function(uh)


def save_vtu(result: SolveResult, config: ProblemConfig) -> Path:
    path = RESULTS_DIR / f"{_stamp(config)}.vtu"
    g = result.grid.copy(deep=True)
    if result.q_vis is not None and "q" not in g.point_data:
        gdim = result.mesh_data.dim if result.mesh_data is not None else config.dim
        g.point_data["q"] = result.q_vis.x.array.reshape(-1, gdim)
    g.save(str(path))
    return path


def save_xdmf(result: SolveResult, config: ProblemConfig) -> Path:
    path = RESULTS_DIR / f"{_stamp(config)}.xdmf"
    _write_xdmf_file(path, result, config.method)
    return path


def save_solution(result: SolveResult, config: ProblemConfig, fmt: str = "vtu") -> Path:
    if fmt == "vtu":
        return save_vtu(result, config)
    return save_xdmf(result, config)


def save_solution_to_temp(result: SolveResult, method: str = "cg") -> str:
    tmp_dir = Path(tempfile.mkdtemp(prefix="boundary_solver_"))
    tmp_xdmf = tmp_dir / "temp.xdmf"
    _write_xdmf_file(tmp_xdmf, result, method)
    return str(tmp_xdmf)


def move_temp_to_results(temp_path: str, config: ProblemConfig) -> Path:
    src_xdmf = Path(temp_path)
    src_h5 = src_xdmf.with_suffix(".h5")

    stem = _stamp(config)
    dst_xdmf = RESULTS_DIR / f"{stem}.xdmf"
    dst_h5 = RESULTS_DIR / f"{stem}.h5"

    if src_h5.exists():
        shutil.move(str(src_h5), str(dst_h5))
        xml_text = src_xdmf.read_text(encoding="utf-8")
        xml_text = xml_text.replace(src_h5.name, dst_h5.name)
        dst_xdmf.write_text(xml_text, encoding="utf-8")
        src_xdmf.unlink(missing_ok=True)
    else:
        shutil.move(str(src_xdmf), str(dst_xdmf))

    return dst_xdmf
