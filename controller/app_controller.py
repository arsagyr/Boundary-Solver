import multiprocessing
from PySide6.QtCore import QObject, QTimer, Signal
from model.problem import ProblemParams, BoundaryCondition
from model.solver import solve_fenics
from model.io_utils import save_solution, save_solution_to_temp, move_temp_to_results
from view.main_window import MainWindow
import shutil
from pathlib import Path


def solver_process(params: ProblemParams, queue: multiprocessing.Queue):
    try:
        grid, uh, msh, anim = solve_fenics(params)

        # Всегда сохраняем временный XDMF (для возможности сохранения в XDMF позже)
        temp_xdmf = save_solution_to_temp(msh, uh)

        queue.put(("success", (grid, temp_xdmf, anim)))
    except Exception as e:
        queue.put(("error", str(e)))


class AppController(QObject):
    def __init__(self, view: MainWindow):
        super().__init__()
        self.view = view
        self.last_grid = None
        self.last_params = None
        self.last_temp_xdmf = None

        self.process = None
        self.result_queue = None
        self.poll_timer = QTimer()
        self.poll_timer.timeout.connect(self.check_process_result)

        self.view.solve_requested.connect(self.on_solve)
        self.view.save_requested.connect(self.on_save)

    def on_solve(self):
        # Сбор bcs
        bcs = {}
        for name, data in self.view.current_bcs.items():
            bcs[name] = BoundaryCondition(
                type=data['type'], value=data['value'], h=data['h'], tag=data['tag']
            )

        is_1d = (self.view.dim_combo.currentIndex() == 1)
        method_idx = self.view.method_combo.currentIndex()
        if method_idx == 1:
            method = 'dg'
        elif method_idx == 2:
            method = 'mixed'
        else:
            method = 'cg'

        eq_type = 'reaction' if self.view.eq_type_combo.currentIndex() == 1 else 'diffusion'
        is_transient = self.view.transient_check.isChecked()

        mesh_path = None
        if self.view.radio_file.isChecked():
            mesh_path = self.view.mesh_path_input.text().strip()
            if not mesh_path:
                self.view.show_error("Выбран режим '.msh', но файл не указан!")
                return

        # --- Подобласти (кусочный k) ---
        try:
            k_by_subdomain = self.view.get_subdomains()
        except ValueError as e:
            self.view.show_error(str(e))
            return

        # Кусочный k имеет смысл только для сетки из .msh (со cell_tags)
        if k_by_subdomain and mesh_path is None:
            self.view.show_error(
                "Заданы подобласти (k), но выбрана стандартная сетка. "
                "Кусочный k требует .msh с тегами подобластей."
            )
            return

        params = ProblemParams(
            dim=1 if is_1d else 2, method=method,
            k=self.view.k_input.value(),
            f=self.view.f_input.value(),
            r=self.view.r_input.value(),
            equation_type=eq_type,
            bcs=bcs,
            mesh_file=mesh_path,
            k_by_subdomain=k_by_subdomain,
            is_transient=is_transient,
            c=self.view.c_input.value(),
            dt=self.view.dt_input.value(),
            T=self.view.T_input.value()
        )
        self.last_params = params

        self.view.set_solving_state()

        self.result_queue = multiprocessing.Queue()
        self.process = multiprocessing.Process(
            target=solver_process, args=(params, self.result_queue)
        )
        self.process.start()
        self.poll_timer.start(100)

    def check_process_result(self):
        if self.result_queue is not None and not self.result_queue.empty():
            status, data = self.result_queue.get()
            self.poll_timer.stop()
            if self.process is not None:
                self.process.join()
                self.process = None

            if status == "success":
                grid, temp_xdmf, anim = data
                self.last_grid = grid
                self.last_temp_xdmf = temp_xdmf
                times, frames = anim if anim else (None, None)
                self.view.set_animation(times, frames)
                self.view.display_grid(grid)
            else:
                self.view.show_error(data)
                self.view.btn_solve.setEnabled(True)
                self.view.btn_solve.setText("Решить")
            return

        # Процесс завершился, а результата нет (SEGV, kill и т.п.)
        if self.process is not None and not self.process.is_alive():
            if self.result_queue is not None and not self.result_queue.empty():
                return  # результат успел прийти, обработаем на следующем тике
            self.poll_timer.stop()
            code = self.process.exitcode
            self.process.join()
            self.process = None
            self.view.show_error(f"Процесс решателя аварийно завершился (код {code}).")

    def on_save(self):
        if self.last_grid is None or self.last_params is None:
            return

        dim_str = "1D" if self.last_params.dim == 1 else "2D"
        method_str = self.last_params.method

        # Определяем формат по выбранному пункту в комбобоксе
        fmt = "vtu" if self.view.save_format_combo.currentIndex() == 0 else "xdmf"

        try:
            if fmt == "vtu":
                saved_path = save_solution(self.last_grid, self.last_params, dim_str, method_str)
                print(f"VTU сохранен: {saved_path}")

            elif fmt == "xdmf":
                if self.last_temp_xdmf:
                    saved_path = move_temp_to_results(
                        self.last_temp_xdmf, self.last_params, dim_str, method_str
                    )
                    print(f"XDMF сохранен: {saved_path}")
                    self.last_temp_xdmf = None
                else:
                    self.view.show_error("Нет данных для сохранения в XDMF.")

        except Exception as e:
            self.view.show_error(f"Ошибка сохранения: {str(e)}")