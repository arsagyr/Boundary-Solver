from PySide6.QtWidgets import (
    QGroupBox, QVBoxLayout, QComboBox, QDoubleSpinBox, QLabel, QSpinBox
)


class BoundaryWidget(QGroupBox):
    """Виджет для настройки одной границы (используется, например, в диалоге)."""

    def __init__(self, title, default_tag=1):
        super().__init__(title)
        layout = QVBoxLayout(self)

        self.tag_spin = QSpinBox()
        self.tag_spin.setRange(1, 100)
        self.tag_spin.setValue(default_tag)
        self.label_tag = QLabel("Tag (Gmsh):")
        layout.addWidget(self.label_tag)
        layout.addWidget(self.tag_spin)

        self.type_combo = QComboBox()
        self.type_combo.addItems(["Dirichlet", "Neumann", "Robin"])
        layout.addWidget(self.type_combo)

        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(-1000, 1000)
        self.value_spin.setDecimals(4)
        layout.addWidget(QLabel("Value:"))
        layout.addWidget(self.value_spin)

        self.h_spin = QDoubleSpinBox()
        self.h_spin.setRange(0, 1000)
        self.h_spin.setValue(1.0)
        self.label_h = QLabel("h (Robin):")
        layout.addWidget(self.label_h)
        layout.addWidget(self.h_spin)

        self.h_spin.setVisible(False)
        self.label_h.setVisible(False)
        self.type_combo.currentTextChanged.connect(self.update_ui)

    def update_ui(self, text):
        is_robin = (text == "Robin")
        self.h_spin.setVisible(is_robin)
        self.label_h.setVisible(is_robin)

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