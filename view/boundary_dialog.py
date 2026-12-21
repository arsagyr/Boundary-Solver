from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
    QTabWidget, QWidget, QFormLayout, QComboBox,
    QDoubleSpinBox, QSpinBox, QLabel
)

from model.config import BoundaryCondition

# Теги стандартной сетки (должны совпадать с model.mesh_utils.BOUNDARY_TAGS)
DEFAULT_TAGS = {'left': 1, 'right': 2, 'top': 3, 'bottom': 4}


class BoundaryTab(QWidget):
    """Вкладка для настройки одной границы."""

    def __init__(self, name, default_tag=1):
        super().__init__()
        layout = QFormLayout(self)

        self.tag_spin = QSpinBox()
        self.tag_spin.setRange(1, 100)
        self.tag_spin.setValue(default_tag)
        self.label_tag = QLabel("Tag (Gmsh):")
        layout.addRow(self.label_tag, self.tag_spin)

        self.type_combo = QComboBox()
        self.type_combo.addItems(["Dirichlet", "Neumann", "Robin"])
        layout.addRow("Тип условия:", self.type_combo)

        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(-1000, 1000)
        self.value_spin.setDecimals(4)
        layout.addRow("Значение (g, q или u_inf):", self.value_spin)

        self.h_spin = QDoubleSpinBox()
        self.h_spin.setRange(0, 1000)
        self.h_spin.setValue(1.0)
        self.label_h = QLabel("Коэффициент h (Robin):")
        layout.addRow(self.label_h, self.h_spin)

        self.h_spin.setVisible(False)
        self.label_h.setVisible(False)
        self.type_combo.currentTextChanged.connect(self.update_ui)

    def update_ui(self, text):
        is_robin = (text == "Robin")
        self.h_spin.setVisible(is_robin)
        self.label_h.setVisible(is_robin)

    def set_tag_editable(self, editable: bool):
        self.tag_spin.setEnabled(editable)
        self.label_tag.setEnabled(editable)
        self.label_tag.setText("Tag (Gmsh):" if editable else "Tag (авто, не меняется):")

    def get_data(self):
        return {
            'type': self.type_combo.currentText().lower(),
            'value': self.value_spin.value(),
            'h': self.h_spin.value(),
            'tag': self.tag_spin.value(),
        }

    def set_data(self, data):
        self.type_combo.setCurrentText(data.get('type', 'dirichlet').capitalize())
        self.value_spin.setValue(data.get('value', 0.0))
        self.h_spin.setValue(data.get('h', 1.0))
        self.tag_spin.setValue(data.get('tag', 1))


class BoundaryDialog(QDialog):
    """Диалоговое окно для настройки всех границ."""

    def __init__(self, parent=None, current_bcs=None, tags_editable=True):
        super().__init__(parent)
        self.setWindowTitle("Настройка граничных условий")
        self.resize(400, 320)

        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        self.boundaries = {}

        for name in ['left', 'right', 'top', 'bottom']:
            tab = BoundaryTab(name.capitalize(), DEFAULT_TAGS[name])
            self.tabs.addTab(tab, name.capitalize())
            self.boundaries[name] = tab

        layout.addWidget(self.tabs)

        if current_bcs:
            for name, data in current_bcs.items():
                if name in self.boundaries:
                    self.boundaries[name].set_data(data)

        for name, tab in self.boundaries.items():
            if not tags_editable:
                tab.tag_spin.setValue(DEFAULT_TAGS[name])
            tab.set_tag_editable(tags_editable)

        btn_layout = QHBoxLayout()
        btn_ok = QPushButton("ОК")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)

    def get_bcs(self) -> dict:
        """Возвращает dict[str, dict] (совместимо с current_bcs в MainWindow)."""
        return {name: tab.get_data() for name, tab in self.boundaries.items()}

    def get_boundary_conditions(self) -> dict:
        """Возвращает dict[str, BoundaryCondition] (dataclass)."""
        out = {}
        for name, data in self.get_bcs().items():
            out[name] = BoundaryCondition(
                type=data['type'],
                value=data['value'],
                h=data['h'],
                tag=data['tag'],
            )
        return out