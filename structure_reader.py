import os
from datetime import datetime

def build_tree(path, prefix="", output=None, max_depth=None, current_depth=0):
    if max_depth is not None and current_depth > max_depth:
        return
    try:
        entries = sorted(os.listdir(path))
    except PermissionError:
        output.append(f"{prefix}└── [нет доступа]")
        return
    
    dirs = [e for e in entries if os.path.isdir(os.path.join(path, e))]
    files = [e for e in entries if os.path.isfile(os.path.join(path, e))]
    items = [(d, True) for d in dirs] + [(f, False) for f in files]
    
    for i, (name, is_dir) in enumerate(items):
        is_last = (i == len(items) - 1)
        connector = "└── " if is_last else "├── "
        full_path = os.path.join(path, name)
        
        if is_dir:
            output.append(f"{prefix}{connector}{name}/")
            ext = "    " if is_last else "│   "
            build_tree(full_path, prefix + ext, output, max_depth, current_depth + 1)
        else:
            output.append(f"{prefix}{connector}{name}")


def save_tree_to_file(root_path=".", output_file="file_tree.txt", max_depth=None):
    root_path = os.path.abspath(root_path)
    lines = [f"Структура файлов: {root_path}",
             f"Создано: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             "=" * 60,
             os.path.basename(root_path) + "/"]
    build_tree(root_path, "", lines, max_depth)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"✅ Схема сохранена в {output_file}")


if __name__ == "__main__":
    path = input("Путь к папке (Enter - текущая): ").strip() or "."
    depth = input("Макс. глубина (Enter - без ограничений): ").strip()
    max_depth = int(depth) if depth.isdigit() else None
    save_tree_to_file(path, "file_tree.txt", max_depth)