"""SR Studio: a local web app for symbolic regression experiments."""

from .codegen import generate_script
from .config import SRConfig
from .data import check_table, load_table
from .runner import run_experiment, save_run

__all__ = ["SRConfig", "generate_script", "check_table", "load_table", "run_experiment", "save_run"]
