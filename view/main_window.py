from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
                               QPushButton, QDoubleSpinBox, QLabel, QGroupBox, 
                               QComboBox, QFileDialog, QLineEdit, QRadioButton, 
                               QButtonGroup, QCheckBox)
from PySide6.QtGui import QAction
from PySide6.QtCore import Signal
from pyvistaqt import QtInteractor
from view.boundary_dialog import BoundaryDialog
import sys

class MainWindow(QMainWindow):
    solve_requested = Signal()
    save_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FEniCSx MVC Solver")
        self.resize(1200, 800)
        
        self.current_bcs = {
            'left': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 1},
            'right': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 2},
            'top': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 3},
            'bottom': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 4}
        }
        
        central = QWidget()
        main_layout = QHBoxLayout(central)
        left_panel = QVBoxLayout()
        
        # --- 1. Блок источника сетки ---
        mesh_group = QGroupBox("Источник сетки")
        mesh_layout = QVBoxLayout()
        self.radio_standard = QRadioButton("Стандартная (авто)")
        self.radio_file = QRadioButton("Из файла .msh")
        self.radio_standard.setChecked(True)
        
        self.mesh_source_group = QButtonGroup(self)
        self.mesh_source_group.addButton(self.radio_standard)
        self.mesh_source_group.addButton(self.radio_file)
        
        self.radio_standard.toggled.connect(self.update_mesh_ui)
        
        mesh_layout.addWidget(self.radio_standard)
        mesh_layout.addWidget(self.radio_file)
        
        self.mesh_path_input = QLineEdit()
        self.mesh_path_input.setPlaceholderText("Путь к .msh файлу")
        self.mesh_path_input.setReadOnly(True)
        
        self.btn_browse = QPushButton("Обзор...")
        self.btn_browse.clicked.connect(self.browse_mesh_file)
        
        mesh_layout.addWidget(self.mesh_path_input)
        mesh_layout.addWidget(self.btn_browse)
        mesh_group.setLayout(mesh_layout)
        left_panel.addWidget(mesh_group)
        
        # --- 2. Блок настроек ---
        settings_group = QGroupBox("Настройки")
        settings_layout = QVBoxLayout()
        self.dim_combo = QComboBox()
        self.dim_combo.addItems(["2D", "1D"])
        self.dim_combo.currentIndexChanged.connect(self.update_ui_dim)
        settings_layout.addWidget(QLabel("Размерность:"))
        settings_layout.addWidget(self.dim_combo)
        
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Классический (CG1)", "Разрывный (DG0)", "Смешанный (RT1 x DG0)"])
        settings_layout.addWidget(QLabel("Метод:"))
        settings_layout.addWidget(self.method_combo)
        
        self.transient_check = QCheckBox("Нестационарная задача")
        self.transient_check.toggled.connect(self.update_transient_ui)
        settings_layout.addWidget(self.transient_check)
        
        settings_group.setLayout(settings_layout)
        left_panel.addWidget(settings_group)
        
        # --- 3. Блок уравнения ---
        eq_group = QGroupBox("Уравнение")
        eq_layout = QVBoxLayout()
        self.eq_type_combo = QComboBox()
        self.eq_type_combo.addItems(["Диффузия", "Диффузия-реакция"])
        self.eq_type_combo.currentIndexChanged.connect(self.update_eq_ui)
        eq_layout.addWidget(QLabel("Тип:"))
        eq_layout.addWidget(self.eq_type_combo)
        
        self.k_input = QDoubleSpinBox(); self.k_input.setValue(1.0)
        self.f_input = QDoubleSpinBox(); self.f_input.setValue(6.0)
        self.r_input = QDoubleSpinBox(); self.r_input.setValue(0.1)
        
        eq_layout.addWidget(QLabel("k (диффузия):")); eq_layout.addWidget(self.k_input)
        eq_layout.addWidget(QLabel("f (источник):")); eq_layout.addWidget(self.f_input)
        
        self.label_r = QLabel("r (реакция):")
        self.label_r.setVisible(False)
        self.r_input.setVisible(False)
        eq_layout.addWidget(self.label_r)
        eq_layout.addWidget(self.r_input)
        
        self.c_input = QDoubleSpinBox(); self.c_input.setValue(1.0)
        self.dt_input = QDoubleSpinBox(); self.dt_input.setValue(0.01); self.dt_input.setSingleStep(0.01)
        self.T_input = QDoubleSpinBox(); self.T_input.setValue(1.0); self.T_input.setSingleStep(0.1)
        
        self.label_c = QLabel("c (теплоемкость):")
        self.label_dt = QLabel("dt (шаг времени):")
        self.label_T = QLabel("T (общее время):")
        
        self.label_c.setVisible(False); self.c_input.setVisible(False)
        self.label_dt.setVisible(False); self.dt_input.setVisible(False)
        self.label_T.setVisible(False); self.T_input.setVisible(False)
        
        eq_layout.addWidget(self.label_c); eq_layout.addWidget(self.c_input)
        eq_layout.addWidget(self.label_dt); eq_layout.addWidget(self.dt_input)
        eq_layout.addWidget(self.label_T); eq_layout.addWidget(self.T_input)
        
        eq_group.setLayout(eq_layout)
        left_panel.addWidget(eq_group)
        
        # --- 4. Блок граничных условий ---
        bc_group = QGroupBox("Граничные условия")
        bc_layout = QVBoxLayout()
        self.btn_bcs = QPushButton("Настроить граничные условия...")
        self.btn_bcs.clicked.connect(self.open_bc_dialog)
        self.lbl_bc_status = QLabel("Текущие: все Dirichlet=0")
        self.lbl_bc_status.setWordWrap(True)
        self.lbl_bc_status.setStyleSheet("color: gray; font-size: 10px;")
        bc_layout.addWidget(self.btn_bcs)
        bc_layout.addWidget(self.lbl_bc_status)
        bc_group.setLayout(bc_layout)
        left_panel.addWidget(bc_group)
            
        # --- 5. Кнопки ---
        self.btn_solve = QPushButton("Решить")
        self.btn_solve.clicked.connect(self.solve_requested.emit)
        left_panel.addWidget(self.btn_solve)
        
        self.btn_save = QPushButton("Сохранить результат")
        self.btn_save.clicked.connect(self.save_requested.emit)
        self.btn_save.setEnabled(False)
        left_panel.addWidget(self.btn_save)
        
        # --- 6. 3D View ---
        self.viewer = QtInteractor(central)
        main_layout.addLayout(left_panel, stretch=1)
        main_layout.addWidget(self.viewer, stretch=3)
        self.setCentralWidget(central)
        
        self.create_menu()
        self.update_mesh_ui()
        self.update_bc_status()

    def open_bc_dialog(self):
        dialog = BoundaryDialog(self, self.current_bcs)
        if dialog.exec():
            self.current_bcs = dialog.get_bcs()
            self.update_bc_status()

    def update_bc_status(self):
        types = [bc['type'].capitalize() for bc in self.current_bcs.values()]
        self.lbl_bc_status.setText(f"Текущие: {', '.join(types)}")

    def update_mesh_ui(self):
        is_file_mode = self.radio_file.isChecked()
        self.mesh_path_input.setVisible(is_file_mode)
        self.btn_browse.setVisible(is_file_mode)
        if not is_file_mode:
            self.mesh_path_input.clear()

    def browse_mesh_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите .msh файл", "", "Gmsh Files (*.msh)")
        if file_path:
            self.radio_file.setChecked(True)
            self.mesh_path_input.setText(file_path)

    def update_ui_dim(self, index):
        is_1d = (index == 1)
        if is_1d:
            self.method_combo.setCurrentIndex(0)
            self.method_combo.setEnabled(False)
        else:
            self.method_combo.setEnabled(True)

    def update_eq_ui(self, index):
        is_reaction = (index == 1)
        self.r_input.setVisible(is_reaction)
        self.label_r.setVisible(is_reaction)

    def update_transient_ui(self, checked):
        self.label_c.setVisible(checked)
        self.c_input.setVisible(checked)
        self.label_dt.setVisible(checked)
        self.dt_input.setVisible(checked)
        self.label_T.setVisible(checked)
        self.T_input.setVisible(checked)
        
        if checked:
            if self.method_combo.currentIndex() != 0:
                self.method_combo.setCurrentIndex(0)
            self.method_combo.setEnabled(False)
        else:
            self.method_combo.setEnabled(True)

    def set_solving_state(self):
        self.btn_solve.setEnabled(False)
        self.btn_solve.setText("Решаю...")
        self.btn_save.setEnabled(False)

    def display_grid(self, grid):
        self.viewer.clear()
        if grid.n_points > 0:
            self.viewer.add_mesh(grid, scalars="u", cmap="viridis", show_edges=True, line_width=0.1)
        self.viewer.reset_camera()
        self.viewer.render()
        
        self.btn_save.setEnabled(True)
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")

    def show_error(self, message):
        print(f"Ошибка решателя: {message}")
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")

    # --- Меню и пресеты ---
    def create_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("Файл")
        
        load_mesh_action = QAction("Загрузить сетку (.msh)...", self)
        load_mesh_action.triggered.connect(self.browse_mesh_file)
        file_menu.addAction(load_mesh_action)
        
        save_action = QAction("Сохранить результат...", self)
        save_action.triggered.connect(self.save_requested.emit)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        exit_action = QAction("Выход", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        preset_menu = menubar.addMenu("Пресеты задач")
        
        p1 = QAction("1.2: 2D Диффузия (Квадрат)", self)
        p1.triggered.connect(self.preset_lab_1_2)
        preset_menu.addAction(p1)
        
        p2 = QAction("6: Диффузия-реакция", self)
        p2.triggered.connect(self.preset_lab_6)
        preset_menu.addAction(p2)
        
        p3 = QAction("7: Диффузия с Робином", self)
        p3.triggered.connect(self.preset_lab_7)
        preset_menu.addAction(p3)
        
        preset_menu.addSeparator()
        p4 = QAction("1D: Задача 1 (u=1 слева, u=0 справа)", self)
        p4.triggered.connect(self.preset_1d_task1)
        preset_menu.addAction(p4)
        
        p5 = QAction("1D: Задача 2 (u=5 слева, Нейман справа)", self)
        p5.triggered.connect(self.preset_1d_task2)
        preset_menu.addAction(p5)

    def reset_ui_to_defaults(self):
        self.radio_standard.setChecked(True)
        self.dim_combo.setCurrentIndex(0)
        self.method_combo.setCurrentIndex(0)
        self.eq_type_combo.setCurrentIndex(0)
        self.k_input.setValue(1.0)
        self.f_input.setValue(1.0)
        self.r_input.setValue(0.0)
        self.transient_check.setChecked(False)
        
        self.current_bcs = {
            'left': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 1},
            'right': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 2},
            'top': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 3},
            'bottom': {'type': 'dirichlet', 'value': 0.0, 'h': 1.0, 'tag': 4}
        }
        self.update_bc_status()

    def preset_lab_1_2(self):
        self.reset_ui_to_defaults()
        self.f_input.setValue(10.0)
        for name in self.current_bcs:
            self.current_bcs[name]['value'] = 0.7
        self.update_bc_status()

    def preset_lab_6(self):
        self.reset_ui_to_defaults()
        self.eq_type_combo.setCurrentIndex(1)
        self.f_input.setValue(1.0)
        self.r_input.setValue(0.1)
        self.current_bcs['left']['value'] = 0.0
        self.current_bcs['top']['value'] = 0.0
        self.current_bcs['bottom']['value'] = 0.0
        self.current_bcs['right']['type'] = 'neumann'
        self.current_bcs['right']['value'] = 0.0
        self.update_bc_status()

    def preset_lab_7(self):
        self.reset_ui_to_defaults()
        self.k_input.setValue(0.3)
        self.f_input.setValue(1.0)
        self.current_bcs['left']['value'] = 0.0
        self.current_bcs['right']['type'] = 'robin'
        self.current_bcs['right']['value'] = 1.0
        self.current_bcs['right']['h'] = 1.0
        self.current_bcs['top']['type'] = 'neumann'
        self.current_bcs['bottom']['type'] = 'neumann'
        self.update_bc_status()

    def preset_1d_task1(self):
        self.reset_ui_to_defaults()
        self.dim_combo.setCurrentIndex(1)
        self.f_input.setValue(6.0)
        self.current_bcs['left']['value'] = 1.0
        self.current_bcs['right']['value'] = 0.0
        self.update_bc_status()

    def preset_1d_task2(self):
        self.reset_ui_to_defaults()
        self.dim_combo.setCurrentIndex(1)
        self.f_input.setValue(3.0)
        self.current_bcs['left']['value'] = 5.0
        self.current_bcs['right']['type'] = 'neumann'
        self.current_bcs['right']['value'] = 0.0
        self.update_bc_status()