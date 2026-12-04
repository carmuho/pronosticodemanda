"""Interfaz de linea de comandos para ejecutar el pronostico de ventas."""

import argparse
import logging

from boreal import Pipeline
from boreal.config import Config
from generate_sample_data import save_sample_data

logger = logging.getLogger(__name__)


class ForecastApplication:
    """Interpreta las opciones de CLI y coordina la ejecucion del pronostico."""

    @staticmethod
    def _build_parser():
        """Crea el parser con las opciones disponibles para la aplicacion."""
        parser = argparse.ArgumentParser(
            description="Ejecutar el pronostico de demanda de ventas"
        )
        parser.add_argument(
            "--input",
            help="Archivo de ventas de entrada (CSV, Excel o Parquet)",
        )
        parser.add_argument("--output", default="output")
        parser.add_argument("--horizon", type=int, default=3)
        parser.add_argument("--test-months", type=int, default=6)
        parser.add_argument("--recursive-min-train", type=int, default=18)
        parser.add_argument("--recursive-step", type=int, default=3)
        parser.add_argument(
            "--skip-recursive-backtest",
            action="store_true",
            help="Omitir el backtesting recursivo",
        )
        return parser

    def run(self, argv=None):
        """Ejecuta la aplicacion y devuelve el codigo de salida."""
        args = self._build_parser().parse_args(argv)
        config = Config(
            horizon=args.horizon,
            test_months=args.test_months,
            recursive_min_train=args.recursive_min_train,
            recursive_step=args.recursive_step,
            enable_recursive_backtest=not args.skip_recursive_backtest,
        )

        # Si no se proporciona un archivo, crear el dataset de demostracion.
        source = args.input
        if source is None:
            source = str(save_sample_data("data/ventas_demo.csv"))
            logger.info("Using generated sample data: %s", source)

        forecast = Pipeline(config).run(source, args.output)
        print(forecast.to_string(index=False))
        return 0


def main(argv=None):
    """Configura el logging y convierte errores esperados en un codigo no cero."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return ForecastApplication().run(argv)
    except (OSError, ValueError) as error:
        logger.error("Forecast execution failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
