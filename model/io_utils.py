import datetime
import tempfile
import shutil
from pathlib import Path
from mpi4py import MPI
from dolfinx import io, fem
 
from model.mesh_utils import dg0_to_p1
 
 
def save_solution(grid, params, dim_str, method):
    """Сохраняет PyVista сетку в .vtu."""
    base_dir = Path(__file__).resolve().parent.parent / "results"
    base_dir.mkdir(parents=True, exist_ok=True)
 
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = base_dir / f"sol_{dim_str}_{method}_k{params.k}_f{params.f}_{timestamp}.vtu"
 
    grid.save(str(filename))
    return filename
 
 
def _is_mixed(uh):
    """Смешанное пространство: есть подпространства, но нет единого блока (bs == 1)."""
    V = uh.function_space
    return V.num_sub_spaces > 0 and V.dofmap.bs == 1
 
 
def _to_writable(msh, uh):
    """
    Приводит функцию к списку полей, которые умеет писать XDMF (Lagrange).
 
    Смешанная функция (RT1 x DG0) напрямую не пишется — это и давало SEGV
    в write_function. Для неё возвращаем:
      "u" — давление/температура, DG0 -> P1,
      "q" — поток, RT1 -> векторный P1.
    Остальные функции возвращаются как есть.
    """
    if not _is_mixed(uh):
        # Обычный DG0 (метод dg) тоже конвертируем в P1
        if uh.function_space.ufl_element().embedded_superdegree == 0:
            u_p1 = dg0_to_p1(msh, uh)
            u_p1.name = "u"
            return [u_p1]
        uh.name = getattr(uh, "name", None) or "u"
        return [uh]
 
    fields = []
 
    # Скалярная часть: DG0 -> P1
    u_dg = uh.sub(1).collapse()
    u_p1 = fem.Function(fem.functionspace(msh, ("Lagrange", 1)))
    u_p1.interpolate(u_dg)
    u_p1.name = "u"
    fields.append(u_p1)
 
    # Поток: RT1 -> векторный P1 (необязательно, не должен ломать сохранение u)
    try:
        q_rt = uh.sub(0).collapse()
        gdim = msh.geometry.dim
        q_p1 = fem.Function(fem.functionspace(msh, ("Lagrange", 1, (gdim,))))
        q_p1.interpolate(q_rt)
        q_p1.name = "q"
        fields.append(q_p1)
    except Exception as e:
        print(f"Warning: не удалось записать поток q: {e}")
 
    return fields
 
 
def save_solution_to_temp(msh, uh):
    """Сохраняет решение во временный XDMF файл."""
    temp_file = tempfile.NamedTemporaryFile(suffix=".xdmf", delete=False)
    temp_path = temp_file.name
    temp_file.close()
 
    fields = _to_writable(msh, uh)
 
    with io.XDMFFile(MPI.COMM_WORLD, temp_path, "w") as file:
        file.write_mesh(msh)
        for field in fields:
            file.write_function(field)
 
    return temp_path
 
 
def move_temp_to_results(temp_path, params, dim_str, method):
    """Перемещает временный XDMF в папку results с красивым именем."""
    base_dir = Path(__file__).resolve().parent.parent / "results"
    base_dir.mkdir(parents=True, exist_ok=True)
 
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    final_path = base_dir / f"sol_{dim_str}_{method}_k{params.k}_f{params.f}_{timestamp}.xdmf"
 
    shutil.move(temp_path, str(final_path))
    # Перемещаем .h5
    temp_h5 = Path(temp_path).with_suffix(".h5")
    if temp_h5.exists():
        final_h5 = final_path.with_suffix(".h5")
        shutil.move(str(temp_h5), str(final_h5))
 
    return final_path
 