from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
                               QPushButton, QDoubleSpinBox, QLabel, QGroupBox, QComboBox)
from PySide6.QtCore import QThread, Signal
from pyvistaqt import QtInteractor
from core.solver import solve_fenics
from gui.boundary_widget import BoundaryWidget

class SolverWorker(QThread):
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, params):
        super().__init__()
        self.params = params

    def run(self):
        try:
            print("Запуск решателя:", self.params) # Отладка
            grid = solve_fenics(self.params)
            print("Результат: min=%.3f, max=%.3f" % (grid["u"].min(), grid["u"].max())) # Отладка
            self.finished.emit(grid)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FEniCSx Solver")
        self.resize(1100, 700)
        
        central = QWidget()
        main_layout = QHBoxLayout(central)
        
        left_panel = QVBoxLayout()
        
        # Настройки
        settings_group = QGroupBox("Настройки")
        settings_layout = QVBoxLayout()
        
        self.dim_combo = QComboBox()
        self.dim_combo.addItems(["2D (Квадрат)", "1D (Отрезок)"])
        self.dim_combo.currentIndexChanged.connect(self.update_ui_dim)
        settings_layout.addWidget(QLabel("Размерность:"))
        settings_layout.addWidget(self.dim_combo)
        
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Классический (CG1)", "Смешанный (RT1 x DG0)"])
        settings_layout.addWidget(QLabel("Метод МКЭ:"))
        settings_layout.addWidget(self.method_combo)
        
        settings_group.setLayout(settings_layout)
        left_panel.addWidget(settings_group)
        
        # Параметры
        eq_group = QGroupBox("Уравнение")
        eq_layout = QVBoxLayout()
        self.k_input = QDoubleSpinBox()
        self.k_input.setValue(1.0)
        self.f_input = QDoubleSpinBox()
        self.f_input.setValue(6.0)
        eq_layout.addWidget(QLabel("k (диффузия):"))
        eq_layout.addWidget(self.k_input)
        eq_layout.addWidget(QLabel("f (источник):"))
        eq_layout.addWidget(self.f_input)
        eq_group.setLayout(eq_layout)
        left_panel.addWidget(eq_group)
        
        # Границы
        self.bcs = {}
        for name in ['left', 'right', 'top', 'bottom']:
            w = BoundaryWidget(name.capitalize())
            self.bcs[name] = w
            left_panel.addWidget(w)
            
        self.update_ui_dim(0) 
            
        self.btn = QPushButton("Решить")
        self.btn.clicked.connect(self.solve)
        left_panel.addWidget(self.btn)
        
        self.viewer = QtInteractor(central)
        
        main_layout.addLayout(left_panel, stretch=1)
        main_layout.addWidget(self.viewer, stretch=3)
        self.setCentralWidget(central)

    def update_ui_dim(self, index):
        is_1d = (index == 1)
        self.bcs['top'].setVisible(not is_1d)
        self.bcs['bottom'].setVisible(not is_1d)
        
        if is_1d:
            self.method_combo.setCurrentIndex(0)
            self.method_combo.setEnabled(False)
        else:
            self.method_combo.setEnabled(True)

    def solve(self):
        is_1d = (self.dim_combo.currentIndex() == 1)
        method = 'mixed' if self.method_combo.currentIndex() == 1 else 'cg'
        
        params = {
            'dim': 1 if is_1d else 2,
            'method': method,
            'k': self.k_input.value(),
            'f': self.f_input.value(),
            'bcs': {name: w.get_data() for name, w in self.bcs.items()}
        }
        
        self.btn.setEnabled(False)
        self.btn.setText("Решаю...")
        self.worker = SolverWorker(params)
        self.worker.finished.connect(self.update_plot)
        self.worker.error.connect(self.handle_error)
        self.worker.start()

    def update_plot(self, grid):
        self.viewer.clear()
        if grid.n_points > 0:
            # Фиксируем шкалу от 0 до 1, чтобы изменение k было заметно
            self.viewer.add_mesh(grid, scalars="u", cmap="viridis", show_edges=True, 
                                clim=[0, 1.0])  
        self.viewer.reset_camera()
        self.viewer.render()
        
        self.btn.setEnabled(True)
        self.btn.setText("Решить")

    def handle_error(self, error_msg):
        print("Ошибка решателя:", error_msg)
        self.btn.setEnabled(True)
        self.btn.setText("Решить")