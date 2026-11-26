# Boundary Solver App (MVC + FEniCSx + PyVista)

Десктопное приложение для решения краевых задач методом конечных элементов с интерактивной 3D-визуализацией. Построено на архитектуре **MVC**.

## 🌟 Особенности
- **Model (Модель):** Чистая математика на FEniCSx, не зависит от GUI. Структуры данных через `dataclasses`.
- **View (Представление):** Интерфейс на PySide6 + PyVista. Только отображение и сбор сигналов.
- **Controller (Контроллер):** Связывает Модель и Представление, управляет фоновыми потоками (`QThread`).

## ⚙️ Возможности
- 1D и 2D режимы.
- Классический МКЭ (CG1) и Смешанный МКЭ (RT1 x DG0).
- Граничные условия: Дирихле, Нейман, Робин.
- Сохранение результатов в формате `.vtu` (для ParaView) в папку `results/`.

## 📦 Установка
Требуется Python 3.10+ и Conda (рекомендуется для FEniCSx).

```bash
conda create -n fenics-env python=3.11
conda activate fenicsx-env
conda install -c conda-forge fenics-dolfinx pyvista pyvistaqt pyside6