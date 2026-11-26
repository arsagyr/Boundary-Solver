import sys
from PySide6.QtWidgets import QApplication
from view.main_window import MainWindow
from controller.app_controller import AppController

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 1. Создаем View (Интерфейс)
    window = MainWindow()
    
    # 2. Создаем Controller (Связующее звено)
    controller = AppController(window)
    
    # 3. Показываем окно и запускаем цикл событий
    window.show()
    sys.exit(app.exec())