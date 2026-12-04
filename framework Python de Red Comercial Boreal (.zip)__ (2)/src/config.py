from dataclasses import dataclass
import logging

from .errors import ErrorLogging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    """Parámetros del pronóstico y del backtesting recursivo."""

    horizon: int = 3
    test_months: int = 6
    recursive_horizons: tuple[int, ...] = (3, 6)
    recursive_min_train: int = 18
    recursive_step: int = 3
    enable_recursive_backtest: bool = True

    @ErrorLogging.log_errors("Validating configuration")
    def __post_init__(self):
        """Rechaza valores inválidos antes de ejecutar el pipeline."""
        if (
            not isinstance(self.horizon, int)
            or isinstance(self.horizon, bool)
            or self.horizon < 1
        ):
            raise ValueError("horizon debe ser entero positivo")
        if (
            not isinstance(self.test_months, int)
            or isinstance(self.test_months, bool)
            or self.test_months < 2
        ):
            raise ValueError("test_months debe ser entero >= 2")

        if self.enable_recursive_backtest:
            # Delegar esta validación evita duplicar las reglas del backtester.
            from .recursive_backtesting import RecursiveBacktester

            RecursiveBacktester(
                self.recursive_horizons,
                self.recursive_min_train,
                self.recursive_step,
            )

        logger.debug("Configuration validated")
