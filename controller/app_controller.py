import multiprocessing
from PySide6.QtCore import QObject, QTimer, Signal
from model.problem import ProblemParams, BoundaryCondition
from model.solver import solve_fenics
from model.io_utils import save_solution
from view.main_window import MainWindow

def solver_process(params: ProblemParams, queue: multiprocessing.Queue):
    try:
        grid = solve_fenics(params)
        queue.put(("success", grid))
    except Exception as e:
        queue.put(("error", str(e)))

class AppController(QObject):
    def __init__(self, view: MainWindow):
        super().__init__()
        self.view = view
        self.last_grid = None
        self.last_params = None
        
        self.process = None
        self.result_queue = None
        self.poll_timer = QTimer()
        self.poll_timer.timeout.connect(self.check_process_result)
        
        self.view.solve_requested.connect(self.on_solve)
        self.view.save_requested.connect(self.on_save)

    def on_solve(self):
        bcs = {}
        for name, data in self.view.current_bcs.items():
            bcs[name] = BoundaryCondition(
                type=data['type'], 
                value=data['value'], 
                h=data['h'],
                tag=data['tag']
            )
            
        is_1d = (self.view.dim_combo.currentIndex() == 1)
        method_idx = self.view.method_combo.currentIndex()
        if method_idx == 1: method = 'dg'
        elif method_idx == 2: method = 'mixed'
        else: method = 'cg'
        
        eq_type = 'reaction' if self.view.eq_type_combo.currentIndex() == 1 else 'diffusion'
        is_transient = self.view.transient_check.isChecked()
        
        mesh_path = None
        if self.view.radio_file.isChecked():
            mesh_path = self.view.mesh_path_input.text().strip()
            if not mesh_path:
                self.view.show_error("Выбран режим '.msh', но файл не указан!")
                return
                
        params = ProblemParams(
            dim=1 if is_1d else 2,
            method=method,
            k=self.view.k_input.value(),
            f=self.view.f_input.value(),
            r=self.view.r_input.value(),
            equation_type=eq_type,
            bcs=bcs,
            mesh_file=mesh_path,
            is_transient=is_transient,
            c=self.view.c_input.value(),
            dt=self.view.dt_input.value(),
            T=self.view.T_input.value()
        )
        self.last_params = params
        
        self.view.set_solving_state()
        
        self.result_queue = multiprocessing.Queue()
        self.process = multiprocessing.Process(
            target=solver_process, 
            args=(params, self.result_queue)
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
                self.on_solved(data)
            else:
                self.view.show_error(data)
                self.view.btn_solve.setEnabled(True)
                self.view.btn_solve.setText("Решить")

    def on_solved(self, grid):
        self.last_grid = grid
        self.view.display_grid(grid)

    def on_save(self):
        if self.last_grid is None or self.last_params is None:
            return
            
        dim_str = "1D" if self.last_params.dim == 1 else "2D"
        method_str = self.last_params.method
        
        try:
            saved_path = save_solution(self.last_grid, self.last_params, dim_str, method_str)
            print(f"Результат сохранен: {saved_path}")
        except Exception as e:
            self.view.show_error(f"Ошибка сохранения: {str(e)}")