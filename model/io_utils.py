from pathlib import Path
import datetime

def save_solution(grid, params, dim_str, method):
    base_dir = Path(__file__).resolve().parent.parent / "results"
    base_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = base_dir / f"sol_{dim_str}_{method}_k{params.k}_f{params.f}_{timestamp}.vtu"
    
    grid.save(str(filename))
    return filename