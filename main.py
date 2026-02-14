import sys
from PyQt6.QtWidgets import QApplication
from ui_window import MainWindow

# Configuración para pantallas de alta resolución (DPI Scaling)
try:
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(1)
except:
    pass

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()