"""Run settings for one symbolic regression experiment.

Every option the web app shows maps to one field here, so the same object can
drive training, code generation and the saved run record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

BINARY_OPERATOR_CHOICES = ["+", "-", "*", "/", "^"]
UNARY_OPERATOR_CHOICES = [
    "square", "cube", "sqrt", "log", "exp", "abs", "sin", "cos", "tanh", "neg",
]


@dataclass
class SRConfig:
    """User-selectable settings for a PySR search plus the train/test split."""

    # Search space
    binary_operators: list[str] = field(default_factory=lambda: ["+", "-", "*", "/", "^"])
    unary_operators: list[str] = field(default_factory=lambda: ["square", "sqrt", "log"])
    limit_power_exponent: bool = True  # constrain "^" so exponents stay simple
    maxsize: int = 30
    maxdepth: int | None = None

    # Search effort
    niterations: int = 100
    populations: int = 31
    population_size: int = 27
    parsimony: float = 0.0
    timeout_in_seconds: int | None = None

    # Reproducibility and execution
    random_state: int = 42
    deterministic: bool = True
    parallelism: str = "serial"  # serial | multithreading | multiprocessing

    # Evaluation
    test_size: float = 0.20
    model_selection: str = "best"  # best | accuracy | score
    run_baselines: bool = True
    include_gplearn: bool = True

    def validate(self) -> list[str]:
        """Return a list of human-readable problems; empty means valid."""
        problems = []
        if not self.binary_operators:
            problems.append("Choose at least one binary operator.")
        unknown = set(self.binary_operators) - set(BINARY_OPERATOR_CHOICES)
        if unknown:
            problems.append(f"Unknown binary operators: {sorted(unknown)}")
        unknown = set(self.unary_operators) - set(UNARY_OPERATOR_CHOICES)
        if unknown:
            problems.append(f"Unknown unary operators: {sorted(unknown)}")
        if not 0.05 <= self.test_size <= 0.5:
            problems.append("Test size must be between 5% and 50%.")
        if self.niterations < 1:
            problems.append("Iterations must be at least 1.")
        if self.maxsize < 5:
            problems.append("Max equation size must be at least 5.")
        if self.deterministic and self.parallelism != "serial":
            problems.append("Deterministic runs require serial parallelism in PySR.")
        if self.model_selection not in ("best", "accuracy", "score"):
            problems.append("Model selection must be best, accuracy or score.")
        return problems

    def pysr_kwargs(self) -> dict:
        """Keyword arguments for PySRRegressor, built only from this config."""
        kwargs = {
            "niterations": self.niterations,
            "binary_operators": list(self.binary_operators),
            "unary_operators": list(self.unary_operators),
            "maxsize": self.maxsize,
            "populations": self.populations,
            "population_size": self.population_size,
            "parsimony": self.parsimony,
            "random_state": self.random_state,
            "deterministic": self.deterministic,
            "parallelism": self.parallelism,
            "model_selection": self.model_selection,
            "progress": False,
            # PySR rewrites hall_of_fame.csv many times per second. Inside a
            # synced or scanned folder (OneDrive, Defender) on Windows those
            # writes can fail with "Invalid argument", so write them to the
            # system temp folder instead. Results are saved under runs/ anyway.
            "temp_equation_file": True,
        }
        if "^" in self.binary_operators and self.limit_power_exponent:
            # Base may be any size, exponent limited to a constant or variable.
            kwargs["constraints"] = {"^": (-1, 1)}
        if self.maxdepth:
            kwargs["maxdepth"] = self.maxdepth
        if self.timeout_in_seconds:
            kwargs["timeout_in_seconds"] = self.timeout_in_seconds
        return kwargs

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SRConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)
