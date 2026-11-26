from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
                               QPushButton, QDoubleSpinBox, QLabel, QGroupBox, QComboBox)
from PySide6.QtCore import Signal
from pyvistaqt import QtInteractor
from view.boundary_widget import BoundaryWidget

class MainWindow(QMainWindow):
    # Сигналы для контроллера
    solve_requested = Signal()
    save_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FEniCSx MVC Solver")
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
        self.k_input = QDoubleSpinBox(); self.k_input.setValue(1.0)
        self.f_input = QDoubleSpinBox(); self.f_input.setValue(6.0)
        eq_layout.addWidget(QLabel("k (диффузия):")); eq_layout.addWidget(self.k_input)
        eq_layout.addWidget(QLabel("f (источник):")); eq_layout.addWidget(self.f_input)
        eq_group.setLayout(eq_layout)
        left_panel.addWidget(eq_group)
        
        # Границы
        self.bcs = {}
        for name in ['left', 'right', 'top', 'bottom']:
            w = BoundaryWidget(name.capitalize())
            self.bcs[name] = w
            left_panel.addWidget(w)
            
        self.update_ui_dim(0) 
            
        # Кнопки
        self.btn_solve = QPushButton("Решить")
        self.btn_solve.clicked.connect(self.solve_requested.emit)
        left_panel.addWidget(self.btn_solve)
        
        self.btn_save = QPushButton("Сохранить результат в results/")
        self.btn_save.clicked.connect(self.save_requested.emit)
        self.btn_save.setEnabled(False)
        left_panel.addWidget(self.btn_save)
        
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

    # Методы для контроллера
    def set_solving_state(self):
        self.btn_solve.setEnabled(False)
        self.btn_solve.setText("Решаю...")
        self.btn_save.setEnabled(False)

    def display_grid(self, grid):
        self.viewer.clear()
        if grid.n_points > 0:
            self.viewer.add_mesh(grid, scalars="u", cmap="viridis", show_edges=True, line_width=1)
        self.viewer.reset_camera()
        self.viewer.render()
        
        self.btn_save.setEnabled(True)
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")

    def show_error(self, message):
        print(f"Ошибка решателя: {message}")
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")