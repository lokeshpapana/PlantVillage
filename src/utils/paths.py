"""Cross-platform path utilities."""
from pathlib import Path
from typing import Union


def get_project_root() -> Path:
    """Get the project root directory."""
    # Start from this file and go up to find the root
    current = Path(__file__).resolve()
    # Go up: paths.py -> utils -> src -> project_root
    return current.parent.parent.parent


def resolve_data_path(relative_path: Union[str, Path]) -> Path:
    """Resolve a relative path from the project root."""
    root = get_project_root()
    path = root / relative_path
    return path.resolve()


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if not."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_results_dir(config=None) -> Path:
    """Get results directory path."""
    root = get_project_root()
    if config and hasattr(config, 'output'):
        results = root / config.output.results_dir
    else:
        results = root / "results"
    return ensure_dir(results)


def get_reports_dir(config=None) -> Path:
    """Get reports directory path."""
    root = get_project_root()
    if config and hasattr(config, 'output'):
        reports = root / config.output.reports_dir
    else:
        reports = root / "reports"
    return ensure_dir(reports)
