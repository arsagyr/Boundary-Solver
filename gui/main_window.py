from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
                               QPushButton, QDoubleSpinBox, QLabel, QGroupBox)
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
            grid = solve_fenics(self.params)
            self.finished.emit(grid)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FEniCSx + PyVista Solver")
        self.resize(1000, 600)
        
        central = QWidget()
        main_layout = QHBoxLayout(central)
        
        # Левая панель
        left_panel = QVBoxLayout()
        
        eq_group = QGroupBox("Уравнение")
        eq_layout = QVBoxLayout()
        self.k_input = QDoubleSpinBox()
        self.k_input.setValue(1.0)
        self.f_input = QDoubleSpinBox()
        self.f_input.setValue(10.0)
        eq_layout.addWidget(QLabel("k (диффузия):"))
        eq_layout.addWidget(self.k_input)
        eq_layout.addWidget(QLabel("f (источник):"))
        eq_layout.addWidget(self.f_input)
        eq_group.setLayout(eq_layout)
        left_panel.addWidget(eq_group)
        
        self.bcs = {}
        for name in ['left', 'right', 'top', 'bottom']:
            w = BoundaryWidget(name.capitalize())
            self.bcs[name] = w
            left_panel.addWidget(w)
            
        self.btn = QPushButton("Решить")
        self.btn.clicked.connect(self.solve)
        left_panel.addWidget(self.btn)
        
        # Правая панель (PyVista)
        self.viewer = QtInteractor(central)
        
        main_layout.addLayout(left_panel, stretch=1)
        main_layout.addWidget(self.viewer, stretch=3)
        self.setCentralWidget(central)

    def solve(self):
        params = {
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
        self.viewer.add_mesh(grid, scalars="u", cmap="viridis", show_edges=True)
        self.viewer.reset_camera()
        self.btn.setEnabled(True)
        self.btn.setText("Решить")

    def handle_error(self, error_msg):
        print("Ошибка решателя:", error_msg)
        self.btn.setEnabled(True)
        self.btn.setText("Решить")