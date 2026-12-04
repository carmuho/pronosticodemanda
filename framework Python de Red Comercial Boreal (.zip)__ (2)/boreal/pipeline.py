import logging

from .cleaning import Cleaning
from .config import Config
from .data_loader import DataLoader
from .Featurebuilder import FeatureBuilder
from .modeling import Modeling
from .errors import ErrorLogging
from .quality import Quality
from .recursive_backtesting import RecursiveBacktester
from .reporting import Reporting

logger = logging.getLogger(__name__)


class Pipeline:
    """Coordina la carga, preparacion, prediccion y exportacion de resultados."""

    def __init__(self, config=None):
        self.config = config or Config()

    @ErrorLogging.log_errors("Running forecasting pipeline")
    def run(self, source, output="output"):
        """Ejecuta el flujo de pronostico y devuelve las predicciones."""
        logger.info("Starting forecasting pipeline")

        # Auditar los datos originales antes de que la limpieza los modifique.
        raw_data = DataLoader().load(source)
        quality_report = Quality().check(raw_data)

        # Preparar las ventas y construir las variables para los modelos.
        cleaned_data = Cleaning().run(raw_data)
        features = FeatureBuilder().build(cleaned_data)

        # Entrenar, medir y generar el pronostico con la configuracion recibida.
        scores, forecast, actuals = Modeling().run(
            features,
            self.config.horizon,
            self.config.test_months,
        )

        # Guardar el reporte principal antes del backtest opcional.
        Reporting().save(
            features,
            scores,
            forecast,
            actuals,
            quality_report,
            output,
        )

        if self.config.enable_recursive_backtest:
            RecursiveBacktester(
                horizons=self.config.recursive_horizons,
                min_train=self.config.recursive_min_train,
                step=self.config.recursive_step,
            ).export(features, output)

        logger.info("Forecasting pipeline complete: %d forecast rows", len(forecast))
        return forecast
