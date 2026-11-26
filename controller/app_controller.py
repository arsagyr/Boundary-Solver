from PySide6.QtCore import QObject, QThread, Signal
from model.problem import ProblemParams, BoundaryCondition
from model.solver import solve_fenics
from model.io_utils import save_solution
from view.main_window import MainWindow

class SolverWorker(QThread):
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, params: ProblemParams):
        super().__init__()
        self.params = params

    def run(self):
        try:
            grid = solve_fenics(self.params)
            self.finished.emit(grid)
        except Exception as e:
            self.error.emit(str(e))

class AppController(QObject):
    def __init__(self, view: MainWindow):
        super().__init__()
        self.view = view
        self.last_grid = None
        self.last_params = None
        
        # Подключаем сигналы View
        self.view.solve_requested.connect(self.on_solve)
        self.view.save_requested.connect(self.on_save)

    def on_solve(self):
        # 1. Сбор данных из View в Model
        bcs = {}
        for name, widget in self.view.bcs.items():
            data = widget.get_data()
            bcs[name] = BoundaryCondition(
                type=data['type'], 
                value=data['value'], 
                h=data['h']
            )
            
        is_1d = (self.view.dim_combo.currentIndex() == 1)
        method = 'mixed' if self.view.method_combo.currentIndex() == 1 else 'cg'
        
        params = ProblemParams(
            dim=1 if is_1d else 2,
            method=method,
            k=self.view.k_input.value(),
            f=self.view.f_input.value(),
            bcs=bcs
        )
        self.last_params = params
        
        # 2. Запуск фонового потока
        self.view.set_solving_state()
        self.worker = SolverWorker(params)
        self.worker.finished.connect(self.on_solved)
        self.worker.error.connect(self.view.show_error)
        self.worker.start()

    def on_solved(self, grid):
        # 3. Отображение результата
        self.last_grid = grid
        self.view.display_grid(grid)

    def on_save(self):
        # 4. Сохранение результата
        if self.last_grid is None or self.last_params is None:
            return
            
        dim_str = "1D" if self.last_params.dim == 1 else "2D"
        method_str = self.last_params.method
        
        saved_path = save_solution(self.last_grid, self.last_params, dim_str, method_str)
        print(f"Результат сохранен: {saved_path}")