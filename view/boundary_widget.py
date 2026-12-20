from PySide6.QtWidgets import QGroupBox, QVBoxLayout, QComboBox, QDoubleSpinBox, QLabel, QSpinBox

class BoundaryWidget(QGroupBox):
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
        self.value_spin.setRange(-100, 100)
        layout.addWidget(QLabel("Value:"))
        layout.addWidget(self.value_spin)
        
        self.h_spin = QDoubleSpinBox()
        self.h_spin.setRange(0, 100)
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
            'tag': self.tag_spin.value()
        }