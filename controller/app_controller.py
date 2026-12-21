import multiprocessing
import queue
import shutil
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from model.config import (
    BoundaryCondition,
    PiecewiseCoefficient,
    ProblemConfig,
    SolverConfig,
    TimeConfig,
)
from view.main_window import MainWindow


def solver_process(config: ProblemConfig, out_queue: multiprocessing.Queue):
    try:
        from model.io_utils import save_solution_to_temp
        from model.solver import solve_problem

        result = solve_problem(config)
        temp_xdmf = save_solution_to_temp(result, method=config.method)

        if result.q_vis is not None and result.grid is not None:
            gdim = result.mesh_data.dim if result.mesh_data is not None else config.dim
            result.grid.point_data["q"] = result.q_vis.x.array.reshape(-1, gdim)

        result.uh = None
        result.q_vis = None
        result.u_vis_fn = None
        result.mesh_data = None

        out_queue.put(("success", (result, str(temp_xdmf) if temp_xdmf else None)))
    except Exception as e:
        out_queue.put(("error", f"{e}\n\n{traceback.format_exc()}"))


class AppController(QObject):
    def __init__(self, view: MainWindow):
        super().__init__()
        self.view = view
        self.last_result = None
        self.last_config = None
        self.last_temp_xdmf = None
        self._xdmf_saved_once = False

        self._mp_ctx = multiprocessing.get_context("spawn")
        self.process = None
        self.result_queue = None

        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.check_process_result)

        self.view.solve_requested.connect(self.on_solve)
        self.view.save_requested.connect(self.on_save)

    def cleanup_process(self):
        self.poll_timer.stop()
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2.0)
            self.process = None
        if self.result_queue is not None:
            self.result_queue.close()
            self.result_queue = None

    def _reset_solve_button(self):
        self.view.btn_solve.setEnabled(True)
        self.view.btn_solve.setText("Решить")

    def on_solve(self):
        if self.process is not None and self.process.is_alive():
            return

        bcs = {
            name: BoundaryCondition(
                type=d["type"], value=d["value"], h=d["h"], tag=d["tag"]
            )
            for name, d in self.view.current_bcs.items()
        }

        method = {0: "cg", 1: "dg", 2: "mixed"}[self.view.method_combo.currentIndex()]
        is_1d = self.view.dim_combo.currentIndex() == 1
        eq_type = "reaction" if self.view.eq_type_combo.currentIndex() == 1 else "diffusion"

        mesh_path = None
        if self.view.radio_file.isChecked():
            mesh_path = self.view.mesh_path_input.text().strip()
            if not mesh_path:
                self.view.show_error("Выбран режим '.msh', но файл не указан!")
                return

        try:
            k_by_subdomain = self.view.get_subdomains()
        except ValueError as e:
            self.view.show_error(str(e))
            return

        if k_by_subdomain and mesh_path is None:
            self.view.show_error("Кусочный k требует .msh с тегами подобластей.")
            return

        k_coef = PiecewiseCoefficient(
            by_subdomain=k_by_subdomain, default=self.view.k_input.value()
        )

        is_transient = self.view.transient_check.isChecked()
        time_cfg = TimeConfig(
            is_transient=is_transient,
            c=self.view.c_input.value(),
            dt=self.view.dt_input.value(),
            T=self.view.T_input.value(),
        )

        solver_cfg = SolverConfig(
            mat_solver="mumps" if method == "mixed" else "petsc",
            icntl_24=1 if method == "mixed" else 0,
            icntl_14=80 if method == "mixed" else 0,
        )

        config = ProblemConfig(
            dim=1 if is_1d else 2,
            method=method,
            k=k_coef,
            f=self.view.f_input.value(),
            r=self.view.r_input.value(),
            equation_type=eq_type,
            bcs=bcs,
            mesh_file=mesh_path,
            time=time_cfg,
            solver=solver_cfg,
        )
        self.last_config = config
        self._xdmf_saved_once = False

        self.cleanup_process()
        self.view.set_solving_state()

        self.result_queue = self._mp_ctx.Queue()
        self.process = self._mp_ctx.Process(
            target=solver_process, args=(config, self.result_queue), daemon=True
        )
        self.process.start()
        self.poll_timer.start(100)

    def check_process_result(self):
        if self.result_queue is None:
            self.poll_timer.stop()
            return

        try:
            status, data = self.result_queue.get_nowait()
        except queue.Empty:
            if self.process is not None and not self.process.is_alive():
                code = self.process.exitcode
                self.cleanup_process()
                self._reset_solve_button()
                self.view.show_error(f"Процесс решателя аварийно завершился (код {code}).")
            return

        self.cleanup_process()
        self._reset_solve_button()

        if status == "success":
            result, temp_xdmf = data
            self.last_result = result
            self.last_temp_xdmf = temp_xdmf
            times, frames = result.anim if result.anim else (None, None)
            self.view.set_animation(times, frames)
            self.view.display_grid(result.grid)
        else:
            self.view.show_error(data)

    def on_save(self):
        if self.last_result is None or self.last_config is None:
            return

        fmt = "vtu" if self.view.save_format_combo.currentIndex() == 0 else "xdmf"
        try:
            if fmt == "xdmf":
                if not self.last_temp_xdmf or not Path(self.last_temp_xdmf).exists():
                    self.view.show_error("Нет временных данных для сохранения в XDMF.")
                    return

                from model.io_utils import move_temp_to_results

                if not self._xdmf_saved_once:
                    saved = move_temp_to_results(self.last_temp_xdmf, self.last_config)
                    self.last_temp_xdmf = str(saved)
                    self._xdmf_saved_once = True
                else:
                    src_xdmf = Path(self.last_temp_xdmf)
                    src_h5 = src_xdmf.with_suffix(".h5")
                    dst_xdmf = src_xdmf.with_name(f"{src_xdmf.stem}_copy{src_xdmf.suffix}")
                    dst_h5 = dst_xdmf.with_suffix(".h5")

                    if src_h5.exists():
                        shutil.copy2(src_h5, dst_h5)
                        xml_text = src_xdmf.read_text(encoding="utf-8")
                        dst_xdmf.write_text(
                            xml_text.replace(src_h5.name, dst_h5.name),
                            encoding="utf-8",
                        )
                    else:
                        shutil.copy2(src_xdmf, dst_xdmf)
                    saved = dst_xdmf
            else:
                results_dir = Path("results")
                results_dir.mkdir(exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                saved = results_dir / f"sol_{self.last_config.dim}D_{self.last_config.method}_{ts}.vtu"
                self.last_result.grid.save(str(saved))

            print(f"Сохранено: {saved}")
        except Exception as e:
            self.view.show_error(f"Ошибка сохранения: {e}")
