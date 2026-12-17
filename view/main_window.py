from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                               QPushButton, QDoubleSpinBox, QLabel, QGroupBox,
                               QComboBox, QFileDialog, QLineEdit, QRadioButton,
                               QButtonGroup, QCheckBox, QSlider, QMessageBox,
                               QSpinBox, QScrollArea,
                               QTableWidget, QTableWidgetItem, QHeaderView)

from PySide6.QtGui import QAction
from PySide6.QtCore import Signal, Qt, QTimer
import numpy as np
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
        # Внутренний контейнер для левой панели — чтобы завернуть в скролл
        left_container = QWidget()
        left_container.setLayout(left_panel)
        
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
        
        # --- 3b. Блок подобластей (кусочный k) ---
        self.subdomain_group = QGroupBox("Подобласти (k)")
        sub_layout = QVBoxLayout()

        self.subdomain_table = QTableWidget(0, 2)
        self.subdomain_table.setHorizontalHeaderLabels(["Тег", "k"])
        self.subdomain_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.subdomain_table.setMaximumHeight(120)
        sub_layout.addWidget(self.subdomain_table)

        sub_btns = QHBoxLayout()
        self.btn_add_sub = QPushButton("+")
        self.btn_del_sub = QPushButton("−")
        self.btn_add_sub.clicked.connect(self._add_subdomain_row)
        self.btn_del_sub.clicked.connect(self._del_subdomain_row)
        sub_btns.addWidget(self.btn_add_sub)
        sub_btns.addWidget(self.btn_del_sub)
        sub_layout.addLayout(sub_btns)

        self.lbl_sub_hint = QLabel("Пусто → используется k выше для всей области")
        self.lbl_sub_hint.setStyleSheet("color: gray; font-size: 10px;")
        self.lbl_sub_hint.setWordWrap(True)
        sub_layout.addWidget(self.lbl_sub_hint)

        self.subdomain_group.setLayout(sub_layout)
        left_panel.addWidget(self.subdomain_group)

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
            
        # --- 5. Блок сохранения ---
        save_group = QGroupBox("Сохранение")
        save_layout = QHBoxLayout()
        
        self.btn_save = QPushButton("Сохранить")
        self.btn_save.clicked.connect(self.save_requested.emit)
        self.btn_save.setEnabled(False)
        
        self.save_format_combo = QComboBox()
        self.save_format_combo.addItems(["VTU (PyVista)", "XDMF (ParaView)"])
        
        save_layout.addWidget(self.btn_save)
        save_layout.addWidget(self.save_format_combo)
        save_group.setLayout(save_layout)
        left_panel.addWidget(save_group)
        
        # --- 6. Блок визуализации ---
        vis_group = QGroupBox("Визуализация")
        vis_layout = QVBoxLayout()
        
        # Чекбокс для показа/скрытия сетки
        self.show_edges_check = QCheckBox("Показывать сетку")
        self.show_edges_check.setChecked(True)  # По умолчанию включено
        self.show_edges_check.toggled.connect(self.on_visual_settings_changed)
        vis_layout.addWidget(self.show_edges_check)
        
        self.label_line_width = QLabel("Толщина линий: 0.1")
        self.line_width_slider = QSlider(Qt.Horizontal)
        self.line_width_slider.setRange(0, 50) 
        self.line_width_slider.setValue(1)  # 0.1
        self.line_width_slider.valueChanged.connect(self.update_line_width_label)
        
        vis_layout.addWidget(self.label_line_width)
        vis_layout.addWidget(self.line_width_slider)
        vis_group.setLayout(vis_layout)
        left_panel.addWidget(vis_group)
        
        # --- 6b. Блок анимации (виден только для нестационарных решений) ---
        self.anim_times = None
        self.anim_data = None
        self.anim_clim = None
        self.display_mesh = None
        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._advance_frame)
 
        self.anim_group = QGroupBox("Анимация по времени")
        anim_layout = QVBoxLayout()
        self.btn_play = QPushButton("▶ Воспроизвести")
        self.btn_play.clicked.connect(self.toggle_play)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self._show_frame)
        self.label_time = QLabel("t = 0")
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        self.fps_spin.setSuffix(" кадров/с")
        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        anim_layout.addWidget(self.btn_play)
        anim_layout.addWidget(self.frame_slider)
        anim_layout.addWidget(self.label_time)
        anim_layout.addWidget(self.fps_spin)
        self.anim_group.setLayout(anim_layout)
        self.anim_group.setVisible(False)
        left_panel.addWidget(self.anim_group)
 
        # --- 7. Кнопка Решить ---
        self.btn_solve = QPushButton("Решить")
        self.btn_solve.clicked.connect(self.solve_requested.emit)
        left_panel.addWidget(self.btn_solve)
        
        # --- 8. 3D View ---
        self.viewer = QtInteractor(central)

        # Левая панель в прокручиваемой области, чтобы при большом числе
        # блоков (анимация, сохранение, визуализация...) всё влезало
        # на экран при небольших разрешениях.
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_container)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setFrameShape(QScrollArea.NoFrame)
        # Ширина: не даём панели «схлопнуться» и не даём растянуться
        left_scroll.setMinimumWidth(320)
        left_scroll.setMaximumWidth(420)

        main_layout.addWidget(left_scroll, stretch=1)
        main_layout.addWidget(self.viewer, stretch=3)
        self.setCentralWidget(central)
        
        self.create_menu()
        self.update_mesh_ui()
        self.update_bc_status()
 
    def on_visual_settings_changed(self):
        """Вызывается при изменении настроек визуализации (чекбокс сетки)."""
        if hasattr(self, 'last_display_grid') and self.last_display_grid is not None:
            self.display_grid(self.last_display_grid)
 
    def update_line_width_label(self, value):
        """Обновляет текст рядом со слайдером и перерисовывает сцену."""
        width = value * 0.1
        self.label_line_width.setText(f"Толщина линий: {width:.1f}")
        if hasattr(self, 'last_display_grid') and self.last_display_grid is not None:
            self.display_grid(self.last_display_grid)
 
    def display_grid(self, grid):
        self.last_display_grid = grid
        self.viewer.clear()
        self.display_mesh = None
        if grid.n_points > 0:
            width = self.line_width_slider.value() * 0.1
            show_edges = self.show_edges_check.isChecked()
            # Копия: анимация меняет скаляры, а исходная (финальная) сетка нужна для сохранения
            self.display_mesh = grid.copy(deep=True)
            self.viewer.add_mesh(self.display_mesh, scalars="u", cmap="viridis",
                                 show_edges=show_edges, line_width=width,
                                 clim=self.anim_clim)
        if self.anim_data is not None:
            self._show_frame(self.frame_slider.value(), render=False)
        self.viewer.reset_camera()
        self.viewer.render()
 
        self.btn_save.setEnabled(True)
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")
 
 
    def open_bc_dialog(self):
        # Теги редактируются только для сетки из файла
        dialog = BoundaryDialog(self, self.current_bcs,
                                tags_editable=self.radio_file.isChecked())
        if dialog.exec():
            self.current_bcs = dialog.get_bcs()
            self.update_bc_status()
 
    def update_bc_status(self):
        types = [bc['type'].capitalize() for bc in self.current_bcs.values()]
        self.lbl_bc_status.setText(f"Текущие: {', '.join(types)}")
 
    def _add_subdomain_row(self, tag=None, k_val=None):
        r = self.subdomain_table.rowCount()
        self.subdomain_table.insertRow(r)
        self.subdomain_table.setItem(r, 0, QTableWidgetItem("" if tag is None else str(tag)))
        self.subdomain_table.setItem(r, 1, QTableWidgetItem("1.0" if k_val is None else str(k_val)))

    def _del_subdomain_row(self):
        r = self.subdomain_table.currentRow()
        if r >= 0:
            self.subdomain_table.removeRow(r)

    def get_subdomains(self):
        """Возвращает dict[int, float] из таблицы. Пустой dict — если таблица пуста."""
        out = {}
        for r in range(self.subdomain_table.rowCount()):
            t_item = self.subdomain_table.item(r, 0)
            v_item = self.subdomain_table.item(r, 1)
            if t_item is None or v_item is None:
                continue
            tag_s = t_item.text().strip()
            val_s = v_item.text().strip()
            if not tag_s or not val_s:
                continue
            try:
                out[int(tag_s)] = float(val_s)
            except ValueError:
                raise ValueError(
                    f"Подобласти, строка {r + 1}: тег/значение не число "
                    f"({tag_s!r}, {val_s!r})"
                )
        return out

    def clear_subdomains(self):
        self.subdomain_table.setRowCount(0)


 
    def update_mesh_ui(self):
        is_file_mode = self.radio_file.isChecked()
        self.mesh_path_input.setVisible(is_file_mode)
        self.btn_browse.setVisible(is_file_mode)
        if not is_file_mode:
            self.mesh_path_input.clear()
 
    def browse_mesh_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите .msh файл", "", "Gmsh Files (*.msh)"
        )
        if not file_path:
            return
        self.radio_file.setChecked(True)
        self.mesh_path_input.setText(file_path)
        self._load_subdomain_tags_from_msh(file_path)

    def _load_subdomain_tags_from_msh(self, path):
        """Читает cell_tags/facet_tags из .msh и заполняет таблицу подобластей."""
        try:
            from dolfinx.io import gmsh as gmshio
            from mpi4py import MPI
            import numpy as np
            mesh_data = gmshio.read_from_msh(path, MPI.COMM_WORLD, rank=0, gdim=2)
        except Exception as e:
            # Не блокируем работу: файл может быть битым или без физических групп
            self.lbl_sub_hint.setText(
                f"Не удалось прочитать теги из .msh: {e}. "
                "Введите теги подобластей вручную."
            )
            return

        cell_tags = getattr(mesh_data, "cell_tags", None)
        facet_tags = getattr(mesh_data, "facet_tags", None)

        if cell_tags is not None:
            tags = sorted(np.unique(cell_tags.values).tolist())
            self.subdomain_table.setRowCount(0)
            for t in tags:
                self._add_subdomain_row(tag=t, k_val=self.k_input.value())
            self.lbl_sub_hint.setText(
                f"Найдены теги подобластей: {tags}. "
                "Задайте k для каждой."
            )

        if facet_tags is not None:
            ftags = sorted(np.unique(facet_tags.values).tolist())
            self.statusBar().showMessage(
                f"Теги границ в файле: {ftags}. "
                "Проверьте соответствие в диалоге граничных условий."
            )
 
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
 
    # ---------------- Анимация ----------------
    def set_animation(self, times, data):
        """Принимает кадры решения (times: (n,), data: (n, число_точек)) или None."""
        self.anim_timer.stop()
        self.btn_play.setText("▶ Воспроизвести")
        if times is None or len(times) < 2:
            self.anim_times = self.anim_data = self.anim_clim = None
            self.anim_group.setVisible(False)
            return
 
        self.anim_times = np.asarray(times)
        self.anim_data = np.asarray(data)
        lo, hi = float(self.anim_data.min()), float(self.anim_data.max())
        if hi - lo < 1e-12:
            hi = lo + 1e-12
        self.anim_clim = [lo, hi]   # единая цветовая шкала на все кадры
 
        last = len(self.anim_times) - 1
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, last)
        self.frame_slider.setValue(last)
        self.frame_slider.blockSignals(False)
        self.label_time.setText(f"t = {self.anim_times[last]:.4g}")
        self.anim_group.setVisible(True)
 
    def _show_frame(self, i, render=True):
        if self.anim_data is None or self.display_mesh is None:
            return
        i = int(max(0, min(i, len(self.anim_times) - 1)))
        self.display_mesh.point_data["u"][:] = self.anim_data[i]
        self.display_mesh.Modified()
        self.label_time.setText(f"t = {self.anim_times[i]:.4g}")
        if render:
            self.viewer.render()
 
    def toggle_play(self):
        if self.anim_timer.isActive():
            self.anim_timer.stop()
            self.btn_play.setText("▶ Воспроизвести")
            return
        if self.frame_slider.value() >= self.frame_slider.maximum():
            self.frame_slider.setValue(0)
        self.anim_timer.start(int(1000 / self.fps_spin.value()))
        self.btn_play.setText("⏸ Пауза")
 
    def _advance_frame(self):
        i = self.frame_slider.value() + 1
        if i > self.frame_slider.maximum():
            self.anim_timer.stop()
            self.btn_play.setText("▶ Воспроизвести")
            return
        self.frame_slider.setValue(i)   # вызовет _show_frame
 
    def _on_fps_changed(self, fps):
        if self.anim_timer.isActive():
            self.anim_timer.setInterval(int(1000 / fps))
 
    def set_solving_state(self):
        self.anim_timer.stop()
        self.btn_play.setText("▶ Воспроизвести")
        self.btn_solve.setEnabled(False)
        self.btn_solve.setText("Решаю...")
        self.btn_save.setEnabled(False)
 
    def show_error(self, message):
        print(f"Ошибка решателя: {message}")
        self.btn_solve.setEnabled(True)
        self.btn_solve.setText("Решить")
        QMessageBox.critical(self, "Ошибка", str(message))
 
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