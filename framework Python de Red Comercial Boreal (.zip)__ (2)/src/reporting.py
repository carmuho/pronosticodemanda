import json, joblib
import logging
from pathlib import Path

from .visualization import Visualization
from .errors import ErrorLogging

logger = logging.getLogger(__name__)


class Reporting:
    """Guarda tablas, visualizaciones y el reporte final del pronóstico."""

    @ErrorLogging.log_errors("Saving forecast reports")
    def save(self, history, metrics, forecast, actuals, quality, output, recursive_metrics=None, recursive_predictions=None, recursive_by_step=None):
        """Exporta los resultados del modelo en el directorio indicado."""
        logger.info("Saving forecast reports to %s", output)
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Guardar cada conjunto de resultados como una tabla reutilizable.
        tables = (
            ("historico", history),
            ("metricas", metrics),
            ("pronostico", forecast),
            ("comparacion_real_predicho", actuals),
        )
        for file_name, table in tables:
            table.to_csv(output_dir / f"{file_name}.csv", index=False)

        # Acompañar las tablas con gráficos y una interpretación en Markdown.
        self.visualizer.plot(history, metrics, output_dir)
        if actuals is not None and not actuals.empty:
            self.visualizer.plot_predictions(actuals, output_dir)
        if recursive_metrics is not None and not recursive_metrics.empty:
            self.visualizer.plot_recursive_horizons(recursive_metrics, output_dir)
        best = metrics.sort_values('MAE').drop_duplicates('categoria')
        report_lines = [
            "# Reporte final de pronostico por categoria",
            "",
            "## Calidad de datos",
            str(quality),
            "",
            "## Comparacion de modelos",
            metrics.round(2).to_markdown(index=False),
            "",
            "## Interpretacion",
            (
                "MAE mide el error promedio en unidades; RMSE penaliza errores "
                "grandes; R2 mide ajuste respecto a la media y WAPE el error "
                "porcentual agregado."
            ),
            "",
            "## Limitaciones",
            (
                "Datos de ejemplo sinteticos; seleccion sobre prueba temporal "
                "con posible optimismo; pronostico recursivo puede acumular "
                "error; ventas observadas no equivalen a demanda si hubo agotados."
            ),
            "",
            "## Recomendaciones",
            (
                "Incorporar ventas reales, validacion temporal adicional, "
                "inventario y nivel sucursal-categoria. Medir reduccion de "
                "faltantes y exceso de inventario antes del despliegue."
            ),
        ]
        report_path = output_dir / "reporte_final.md"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")

        logger.info("Forecast reports saved to %s", output_dir)

    def json(self, name, data):
        try:
            output_path = self.root / "reports" / name
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump(
                    data,
                    output_file,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            logger.info("Reporte JSON guardado: %s", output_path)
        except (OSError, TypeError, ValueError) as exc:
            logger.exception("Error al guardar el reporte JSON: %s", name)
            """raise ReportingError(str(exc)) from exc"""

    def save_model(self, name, model):
        try:
            output_path = self.root / "models" / f"{name}.joblib"
            joblib.dump(model, output_path)
            logger.info("Modelo guardado: %s", output_path)
        except (OSError, TypeError, ValueError) as exc:
            logger.exception("Error al guardar el modelo: %s", name)
            """raise ReportingError(str(exc)) from exc   """
