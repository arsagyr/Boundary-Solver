````markdown
# Инструкция по выполнению задач 1.2 – 1.5

Проект **Boundary-Solver** (PySide6 + FEniCSx + PyVista, MVC).
Все четыре задачи решаются на **одной и той же** геометрии, одном наборе маркеров и одном наборе граничных условий — меняется только численный метод (и, для 1.3, включается нестационарный режим).

---

## 0. Общая постановка (задание 1.2)

Эллиптическая задача с неоднородным коэффициентом:

$$
-\nabla\cdot\bigl(k(x)\nabla u\bigr)=0,\qquad x\in\Omega,
$$

граничные условия:

| Граница | Условие | Тип | Параметры |
|---|---|---|---|
| $\Gamma_L$ (left) | $u=g_L$ | Dirichlet | значение $g_L$ |
| $\Gamma_R$ (right) | $u=g_R$ | Dirichlet | значение $g_R$ |
| $\Gamma_B$ (bottom) | $-k\dfrac{\partial u}{\partial n}=\alpha\,(u-g_B)$ | Robin | значение $g_B$, коэффициент $h=\alpha$ |
| $\Gamma_T$ (top) | $-k\dfrac{\partial u}{\partial n}=\beta\,(u-u_T)$ | Robin | значение $u_T$, коэффициент $h=\beta$ |

- $\Omega=(0,1)^2$ — единичный квадрат с **круглой подобластью в центре**;
- $k(x)$ постоянно внутри каждой подобласти: $k_{\text{круг}}$ в круге, $k_{\text{внеш}}$ вне круга;
- $\alpha,\beta,g_L,g_R,g_B,u_T$ — **числа** (константы на своей границе);
- используются **маркеры подобластей** (`cell_tags`) и **маркеры границ** (`facet_tags`).

> В тексте задания конкретные значения не указаны — ниже используются демонстрационные. При наличии чисел в методичке подставьте их.

**Демонстрационные значения:**

| Параметр | Значение |
|---|---|
| $g_L$ | 0.0 |
| $g_R$ | 1.0 |
| $g_B$ | 0.0 |
| $u_T$ | 1.0 |
| $\alpha$ | 2.0 |
| $\beta$ | 3.0 |
| $k_{\text{круг}}$ | 1.0 |
| $k_{\text{внеш}}$ | 10.0 |

---

## 1. Единая подготовка (нужна для всех задач)

### 1.1. Сетка `disk_square.msh`

Создайте `examples/make_disk_square.py`:

```python
"""
Генерация сетки: единичный квадрат [0,1]^2 с круглой подобластью
радиуса r в центре (0.5, 0.5).

Физические группы:
  Подобласти (cell_tags):  circle=10, outer=20
  Границы   (facet_tags):  left=1, right=2, top=3, bottom=4

Запуск:  python examples/make_disk_square.py
Выход:   examples/disk_square.msh
"""
import gmsh

def main(out_path="examples/disk_square.msh", r=0.25, lc=0.02):
    gmsh.initialize()
    gmsh.model.add("disk_square")
    occ = gmsh.model.occ

    rect = occ.addRectangle(0, 0, 0, 1, 1)
    disk = occ.addDisk(0.5, 0.5, 0, r, r)
    occ.fragment([(2, rect)], [(2, disk)])
    occ.synchronize()

    surfaces = gmsh.model.getEntities(2)
    circle_surfaces, outer_surfaces = [], []
    for dim, tag in surfaces:
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        if (xmin >= 0.5 - r - 1e-6 and xmax <= 0.5 + r + 1e-6 and
            ymin >= 0.5 - r - 1e-6 and ymax <= 0.5 + r + 1e-6):
            circle_surfaces.append(tag)
        else:
            outer_surfaces.append(tag)

    gmsh.model.addPhysicalGroup(2, circle_surfaces, tag=10)
    gmsh.model.addPhysicalGroup(2, outer_surfaces, tag=20)

    def _collect_edges(pred):
        edges = []
        for dim, tag in gmsh.model.getEntities(1):
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
            if pred(xmin, ymin, xmax, ymax):
                edges.append(tag)
        return edges

    eps = 1e-6
    b_tags = {
        "left":   (1, lambda a, b, c, d: abs(a) < eps and abs(c) < eps),
        "right":  (2, lambda a, b, c, d: abs(a - 1) < eps and abs(c - 1) < eps),
        "bottom": (4, lambda a, b, c, d: abs(b) < eps and abs(d) < eps),
        "top":    (3, lambda a, b, c, d: abs(b - 1) < eps and abs(d - 1) < eps),
    }
    for name, (tag, pred) in b_tags.items():
        edges = _collect_edges(pred)
        if edges:
            gmsh.model.addPhysicalGroup(1, edges, tag=tag)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
    gmsh.model.mesh.generate(2)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(out_path)
    gmsh.finalize()
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
```

Запуск: `python examples/make_disk_square.py`.

### 1.2. Теги

| Что | Тег |
|---|---|
| подобласть «круг» | 10 |
| подобласть «внешняя область» | 20 |
| граница left | 1 |
| граница right | 2 |
| граница top | 3 |
| граница bottom | 4 |

### 1.3. Правки ядра под кусочный $k$ (общие для всех методов)

**`model/problem.py`** — добавить поле:

```python
k_by_subdomain: Dict[int, float] = field(default_factory=dict)
```

**`model/mesh_utils.py`** — добавить:

```python
def build_k_function(msh, cell_tags, k_by_subdomain, k_default=1.0):
    """DG0-функция k(x): k_default на всей области,
    значение k_by_subdomain[tag] на ячейках с этим cell_tag."""
    from dolfinx import fem
    Vk = fem.functionspace(msh, ("DG", 0))
    k_func = fem.Function(Vk)
    k_func.x.array[:] = float(k_default)
    if cell_tags is not None and k_by_subdomain:
        tdim = msh.topology.dim
        for tag, val in k_by_subdomain.items():
            cells = cell_tags.find(tag).astype(np.int32)
            if len(cells) == 0:
                continue
            dofs = fem.locate_dofs_topological(Vk, tdim, cells)
            k_func.x.array[dofs] = float(val)
    return k_func
```

**`model/solver.py`** — при загрузке `.msh` читать и `cell_tags`:

```python
cell_tags = None
if params.mesh_file:
    from dolfinx.io import gmsh as gmshio
    mesh_data = gmshio.read_from_msh(params.mesh_file, MPI.COMM_WORLD, rank=0, gdim=dim)
    msh = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    cell_tags = mesh_data.cell_tags
```

и вместо `k = fem.Constant(msh, params.k)`:

```python
if params.k_by_subdomain:
    k = build_k_function(msh, cell_tags, params.k_by_subdomain, k_default=params.k)
else:
    k = fem.Constant(msh, default_scalar_type(params.k))
```

Передавать `k` в `solve_cg` / `solve_dg` / `solve_mixed` как раньше — они уже принимают UFL-выражение/функцию.

> В `solver.py` также стоит добавить проверку тегов подобластей (аналогично проверке `facet_tags`), чтобы при несуществующем теге выдавалось понятное `ValueError`.

### 1.4. GUI: блок «Подобласти (k)»

В `view/main_window.py` после блока «Уравнение»:

```python
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView

self.subdomain_group = QGroupBox("Подобласти (k)")
sub_layout = QVBoxLayout()
self.subdomain_table = QTableWidget(0, 2)
self.subdomain_table.setHorizontalHeaderLabels(["Тег", "k"])
self.subdomain_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
self.subdomain_table.setMaximumHeight(120)
sub_layout.addWidget(self.subdomain_table)

sub_btns = QHBoxLayout()
self.btn_add_sub = QPushButton("+");  self.btn_del_sub = QPushButton("−")
self.btn_add_sub.clicked.connect(lambda: self._add_subdomain_row())
self.btn_del_sub.clicked.connect(self._del_subdomain_row)
sub_btns.addWidget(self.btn_add_sub); sub_btns.addWidget(self.btn_del_sub)
sub_layout.addLayout(sub_btns)
self.subdomain_group.setLayout(sub_layout)
left_panel.addWidget(self.subdomain_group)
```

Методы:

```python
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
    out = {}
    for r in range(self.subdomain_table.rowCount()):
        t = self.subdomain_table.item(r, 0); v = self.subdomain_table.item(r, 1)
        if t is None or v is None: continue
        ts, vs = t.text().strip(), v.text().strip()
        if not ts or not vs: continue
        try: out[int(ts)] = float(vs)
        except ValueError:
            raise ValueError(f"Подобласти, строка {r+1}: не числа ({ts!r}, {vs!r})")
    return out
```

При выборе `.msh` — автозаполнение таблицы тегами из `cell_tags` (через `gmshio.read_from_msh`).

### 1.5. GUI: передача в контроллер

В `controller/app_controller.py` в `on_solve`:

```python
try:
    k_by_subdomain = self.view.get_subdomains()
except ValueError as e:
    self.view.show_error(str(e)); return
```

и в `ProblemParams(...)` добавить `k_by_subdomain=k_by_subdomain`.

---

## 2. Задание 1.2 — Классический МКЭ (CG1)

### 2.1. Что решаем

Та же эллиптическая задача с неоднородным $k$. Допустим **любой** из трёх методов; ниже — CG1 (проще и быстрее).

### 2.2. Дискретизация

$P_1$ (Lagrange), слабая форма:
$$
\int_\Omega k\nabla u\cdot\nabla v\,dx + \int_{\Gamma_B}\alpha\,u\,v\,ds + \int_{\Gamma_T}\beta\,u\,v\,ds
= \int_{\Gamma_B}\alpha\,g_B\,v\,ds + \int_{\Gamma_T}\beta\,u_T\,v\,ds.
$$
Dirichlet на $\Gamma_L,\Gamma_R$ — существенные (`dirichletbc`).

### 2.3. Шаги в GUI

1. `python main.py`.
2. **Источник сетки** → «Из файла .msh» → `examples/disk_square.msh`.  
   В блоке «Подобласти (k)» появятся теги `10`, `20`.
3. **Настройки**: 2D, **Классический (CG1)**, «Нестационарная задача» — выкл.
4. **Уравнение**: тип **Диффузия**, `f = 0`, `k` — любое (перекроется таблицей).
5. **Подобласти (k)**: `10 → k_круг`, `20 → k_внеш`.
6. **Настроить граничные условия...**:

   | Вкладка | Тип | Значение | h | Tag |
   |---|---|---|---|---|
   | Left | Dirichlet | $g_L$ | — | 1 |
   | Right | Dirichlet | $g_R$ | — | 2 |
   | Top | Robin | $u_T$ | $\beta$ | 3 |
   | Bottom | Robin | $g_B$ | $\alpha$ | 4 |

7. **«Решить»**.
8. **«Сохранить»** → VTU или XDMF.

### 2.4. Что ожидать

- Поле $u$ гладкое внутри каждой подобласти.
- На границе круга нормальная компонента потока $q=k\nabla u$ непрерывна.
- При $k_{\text{круг}}<k_{\text{внеш}}$ градиент внутри круга больше.

---

## 3. Задание 1.3 — Нестационарная задача

### 3.1. Постановка

$$
c\frac{\partial u}{\partial t} - \nabla\cdot\bigl(k(x)\nabla u\bigr)=0,
\qquad x\in\Omega,\ t\in(0,T],
$$
начальное условие $u|_{t=0}=0$ (в текущем коде), граничные условия — **из задания 1.2** (Dirichlet L/R, Robin B/T). Геометрия и маркеры — те же.

### 3.2. Дискретизация по времени

Неявная схема Эйлера (безусловно устойчива):
$$
\frac{c\,u^{n+1}-c\,u^n}{\Delta t} + A u^{n+1}=0,
$$
где $A$ — оператор диффузии на $P_1$ (CG1). В `cg_method.py` это уже реализовано:
`lhs = M + dt * a`, `rhs = action(M, u_n) + dt * L`.

### 3.3. Правка `cg_method.py` под кусочный $k$ (и опц. $c$)

Заменить `k` в форме на `k_func` (если число — `fem.Constant`, если `fem.Function` — как есть). Аналогично для `params.c` в блоке `M = c_func * u * v * dx`.

### 3.4. Шаги в GUI

1. Сетка `.msh`, подобласти — как в 1.2.
2. **Настройки**: 2D, **Классический (CG1)**, **«Нестационарная задача» — вкл.**  
   (Mixed и DG0 нестационарный режим не поддерживают — метод принудительно станет CG1.)
3. **Уравнение**: Диффузия, `f = 0`, `k` — любое; появятся поля:
   - `c` — теплоёмкость (например, 1.0);
   - `dt` — шаг (например, 0.01);
   - `T` — общее время (например, 1.0).
4. **Подобласти (k)**: `10 → k_круг`, `20 → k_внеш`.
5. **Граничные условия** — как в 1.2 (таблица выше).
6. **«Решить»**.
7. Внизу левой панели появится блок **«Анимация по времени»**:
   - слайдер кадров, `t = ...`;
   - «▶ Воспроизвести / ⏸ Пауза»;
   - FPS.
8. **«Сохранить»** → VTU (финальный кадр) или XDMF.

### 3.5. Что ожидать

- При $t\to\infty$ решение выходит на стационарное, совпадающее с решением 1.2.
- Градиент на границе круга сохраняется во времени; поток непрерывен.
- При нулевых ГУ и $u_0=0$ решение остаётся нулём на всех кадрах.
- При уменьшении $dt$ ошибка по времени падает ~вдвое (порядок $O(\Delta t)$).

---

## 4. Задание 1.4 — Смешанный МКЭ ($RT_1\times DG_0$)

### 4.1. Постановка

Та же задача 1.2, но в смешанной форме: вводится поток $\mathbf{q}=k\nabla u$,
$$
\begin{cases}
k^{-1}\mathbf{q}-\nabla u=0,\\
\nabla\cdot\mathbf{q}=0,
\end{cases}
\qquad \mathbf{q}\in RT_1,\quad u\in DG_0.
$$

### 4.2. Соответствие ГУ в смешанной постановке

| Условие из 1.2 | Тип в смешанной постановке | Как в `mixed_method.py` |
|---|---|---|
| $u=g_L$ на $\Gamma_L$ | естественное | $g_L\,(\mathbf{r}\cdot\mathbf{n})$ в правой части |
| $u=g_R$ на $\Gamma_R$ | естественное | $g_R\,(\mathbf{r}\cdot\mathbf{n})$ в правой части |
| $-k\partial u/\partial n=\alpha(u-g_B)$ | естественное | $u=g_B-\dfrac{\mathbf{q}\cdot\mathbf{n}}{\alpha}$ |
| $-k\partial u/\partial n=\beta(u-u_T)$ | естественное | $u=u_T-\dfrac{\mathbf{q}\cdot\mathbf{n}}{\beta}$ |

### 4.3. Правка `mixed_method.py` под кусочный $k$

Было:
```python
kinv = fem.Constant(msh, default_scalar_type(1.0 / params.k))
```
Стало:
```python
if isinstance(k, (int, float)):
    k_func = fem.Constant(msh, default_scalar_type(k))
else:
    k_func = k
kinv = 1.0 / k_func
```
Остальное (Robin-слагаемые, `_flux_lift`, MUMPS) — без изменений.

### 4.4. Шаги в GUI

1. Сетка `.msh`, подобласти — как в 1.2.
2. **Настройки**: 2D, **Смешанный (RT1 x DG0)**, нестационарная — выкл.
3. **Уравнение**: Диффузия, `f = 0`, `k` — любое.
4. **Подобласти (k)**: `10 → k_круг`, `20 → k_внеш`.
5. **Граничные условия** — как в 1.2.
6. **«Решить»**.
7. **«Сохранить»** → **XDMF** (в нём сохраняются оба поля: `u` и `q`; VTU содержит только `u`).

### 4.5. Что ожидать

- $u$ (DG0) разрывно на границе круга — допустимо.
- Поток $\mathbf{q}$ (RT1) непрерывен по нормальной компоненте через все внутренние рёбра и границу круга.
- Решение согласовано с 1.2 по интегралам $\int u\,dx$ и потокам $\int \mathbf{q}\cdot\mathbf{n}\,ds$.

### 4.6. Ограничения

- Mixed работает только в **2D** и только **стационарно**.
- Для седловой системы используется прямой решатель MUMPS (`pc_factor_mat_solver_type = mumps`).

---

## 5. Задание 1.5 — Разрывный МКЭ ($DG_0$, TPFA)

### 5.1. Постановка

Та же задача 1.2, но методом $DG_0$ с двухточечной схемой потока (TPFA):
$u$ кусочно-постоянна, поток через грань
$$
T_f=\frac{1}{d_-/k_-+d_+/k_+},\qquad d_\pm=\frac{2V_\pm}{3A_f},
$$
где $V_\pm$ — объёмы соседних треугольников, $A_f$ — длина грани.
На границе — полуячейка $d_{bnd}=2V/(3A)$ и штраф/полуячейка для Dirichlet/Robin.

### 5.2. Ключевая правка `dg_method.py` — гармоническое среднее $k$ на внутренних гранях

В исходном коде на внутренних гранях стояло `(k / d_int) * (u('+') - u('-')) * ...`, где `k` берётся с одной стороны — на границе круга это **неверно**. Заменить на:

```python
A_f = area('+')
d_plus  = 2.0 * vol('+') / (3.0 * A_f)
d_minus = 2.0 * vol('-') / (3.0 * A_f)

T_int = 1.0 / (d_plus / k_func('+') + d_minus / k_func('-'))
a = T_int * (u('+') - u('-')) * (v('+') - v('-')) * ufl.dS
```

где `k_func` — либо `fem.Constant` (однородный случай), либо `fem.Function(DG0)` из `build_k_function`. Патч обратно совместим: при `k_+ = k_-` и равномерной сетке даёт `k / d_int`.

Граничные грани (Dirichlet/Robin) менять не нужно: там `k` — значение в прилегающей ячейке, и `h_eff = 1/(d_bnd/k + 1/h)` — корректная TPFA-формула.

### 5.3. Шаги в GUI

1. Сетка `.msh`, подобласти — как в 1.2.
2. **Настройки**: 2D, **Разрывный (DG0)**, нестационарная — выкл.
3. **Уравнение**: Диффузия, `f = 0`, `k` — любое.
4. **Подобласти (k)**: `10 → k_круг`, `20 → k_внеш`.
5. **Граничные условия** — как в 1.2.
6. **«Решить»**.
7. **«Сохранить»** → VTU (поле $u$ сглажено `dg0_to_p1`) или XDMF.

### 5.4. Что ожидать

- Поле $u$ кусочно-постоянно (на экране — сглаженное).
- На границе круга поток непрерывен (TPFA с гармоническим средним $k$).
- При $k_{\text{круг}}=k_{\text{внеш}}$ решение близко к CG1 (расхождение на неортогональной треугольной сетке 1–2 %).
- При $k_{\text{круг}}\ne k_{\text{внеш}}$ градиент внутри круга больше.

### 5.5. Ограничения

- TPFA точен на **ортогональных** сетках; треугольная сетка Gmsh вокруг круга не ортогональна, поэтому на грубых сетках возможна потеря точности. При измельчении (`lc` меньше) ошибка убывает.
- Нестационарный режим DG0 не поддерживается.

---

## 6. Сводная таблица

| Задание | Метод | Нестационар | Особые правки | Сохранение |
|---|---|---|---|---|
| **1.2** | CG1 (любой) | нет | `k_by_subdomain`, `build_k_function`, `solver.py`, GUI | VTU / XDMF |
| **1.3** | CG1 | **да** | то же + `cg_method.py` (кусочный $k$, опц. $c$) | VTU (финал) |
| **1.4** | Mixed $RT_1\times DG_0$ | нет | то же + `mixed_method.py` (`1/k_func`) | **XDMF** (u и q) |
| **1.5** | DG0 (TPFA) | нет | то же + `dg_method.py` (гармоническое среднее $k$) | VTU / XDMF |

---

## 7. Проверка корректности (общая для 1.2–1.5)

1. **Однородный $k$:** при $k_{\text{круг}}=k_{\text{внеш}}$ решение совпадает с однородным случаем (сравнить CG1 / DG0 / Mixed между собой — интегралы $\int u\,dx$ и потоки $\int q\cdot n\,ds$ должны сходиться).
2. **Контраст $k$:** при $k_{\text{круг}}=1$, $k_{\text{внеш}}=10$ градиент внутри круга больше; поток через границу круга непрерывен.
3. **Robin:** при $\alpha=10^6$ на bottom решение «прилипает» к $g_B$; аналогично $\beta$ на top.
4. **Несуществующий тег:** ввести `999` → `ValueError` с перечнем доступных тегов.
5. **1.3 — стабилизация:** при $T=5$, $dt=0.05$ сравнить с решением 1.2 — совпадение с точностью до $O(\Delta t)$.
6. **1.3 — нулевой тест:** все ГУ = 0, $u_0=0$ ⇒ $u\equiv 0$ на всех кадрах.
7. **1.3 — порядок по времени:** $dt = 0.1, 0.05, 0.025$ до одного $T$ — ошибка уменьшается вдвое.
8. **1.4 — непрерывность потока:** $\int_{\text{круг}}\nabla\cdot\mathbf{q}\,dx+\int_{\text{внеш}}\nabla\cdot\mathbf{q}\,dx=\int_{\partial\Omega}\mathbf{q}\cdot\mathbf{n}\,ds$.
9. **Сохранение:** открыть `.vtu` / `.xdmf` в ParaView — поля `u` (и `q` для Mixed) совпадают с GUI.

---

## 8. Типичные ошибки

| Симптом | Причина | Решение |
|---|---|---|
| `ModuleNotFoundError: model` | запуск `tests/verify.py` не из корня | `sys.path.insert(0, ...)` или `python -m tests.verify` |
| `ValueError: На сетке нет граней с тегами...` | в `.msh` нет нужных `facet_tags` | проверить Gmsh-скрипт |
| `ValueError: На сетке нет ячеек с тегами...` | нет `cell_tags` с введёнными тегами | проверить физические группы подобластей (`10`,`20`) |
| Решение «плоское», нет контраста на круге | `k_by_subdomain` не дошёл до решателя | проверить `solver.py` — используется `build_k_function`, а не `Constant(params.k)` |
| Поток через круг неверный (DG0) | не усреднён $k$ на внутренних гранях | патч `dg_method.py` (п. 5.2) |
| `TypeError` в UFL (`1.0 / Constant`) | `mixed_method.py` не пропатчен | `kinv = 1.0 / k_func` |
| Процесс падает с SEGV | MUMPS на большой сетке | увеличить `lc` в Gmsh-скрипте |
| Нестационар не запускается с Mixed/DG0 | поддерживается только CG1 | выбрать «Классический (CG1)» |
````