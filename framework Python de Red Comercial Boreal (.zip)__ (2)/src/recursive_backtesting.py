"""Backtesting recursivo sin utilizar ventas futuras como características."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import ErrorLogging
from .evaluation import Evaluation
from .Featurebuilder import FEATURES, FeatureBuilder
from .modeling import Modeling

logger = logging.getLogger(__name__)


class RecursiveBacktester:
    """Evalúa pronósticos recursivos en varios horizontes y orígenes."""

    @ErrorLogging.log_errors("Initializing recursive backtester")
    def __init__(self, horizons=(3, 6), min_train=18, step=3):
        if not horizons or any(
            type(horizon) is not int or horizon < 1 for horizon in horizons
        ):
            raise ValueError("Los horizontes deben ser enteros positivos")
        if (
            type(min_train) is not int
            or min_train < 6
            or type(step) is not int
            or step < 1
        ):
            raise ValueError("min_train >= 6 y step >= 1")

        self.horizons = tuple(sorted(set(horizons)))
        self.min_train = min_train
        self.step = step

    @ErrorLogging.log_errors("Running recursive backtest")
    def run(self, features, models=None):
        """Genera predicciones y métricas para cada categoría y origen temporal."""
        logger.info("Running recursive backtest for %d feature rows", len(features))
        if features.empty:
            raise ValueError("No hay datos para backtesting")

        required_columns = set(FEATURES + ["categoria", "mes", "unidades"])
        missing_columns = required_columns - set(features.columns)
        if missing_columns:
            raise ValueError(f"Faltan columnas: {sorted(missing_columns)}")

        model_factories = Modeling().factories if models is None else models
        if not model_factories:
            raise ValueError("Debe existir al menos un modelo")

        records = []
        feature_builder = FeatureBuilder()
        max_horizon = max(self.horizons)

        for category, category_features in features.groupby("categoria"):
            category_features = (
                category_features.sort_values("mes").reset_index(drop=True)
            )
            dates = pd.to_datetime(category_features["mes"])
            if dates.duplicated().any() or not dates.dt.is_month_start.all():
                raise ValueError(f"Fechas mensuales invalidas o duplicadas: {category}")

            # Los rezagos recursivos requieren fechas mensuales sin huecos.
            expected_dates = pd.date_range(
                dates.iloc[0],
                dates.iloc[-1],
                freq="MS",
            )
            if len(expected_dates) != len(dates) or not (expected_dates == dates).all():
                raise ValueError(
                    f"Hay meses faltantes en {category}; "
                    "no se pueden construir rezagos fiables"
                )

            minimum_history = self.min_train + max_horizon
            if len(category_features) < minimum_history:
                raise ValueError(
                    f"Historial insuficiente para {category}: "
                    f"se requieren {minimum_history} meses con rezagos"
                )

            last_cutoff = len(category_features) - max_horizon + 1
            for cutoff in range(self.min_train, last_cutoff, self.step):
                training_data = category_features.iloc[:cutoff]
                forecast_origin = dates.iloc[cutoff - 1]
                known_values = list(training_data["unidades"].astype(float))

                for model_name, model_factory in model_factories.items():
                    model = model_factory()
                    model.fit(
                        training_data[FEATURES],
                        training_data["unidades"],
                    )

                    # Alimentar cada paso con la predicción anterior, nunca con el real.
                    recursive_values = known_values.copy()
                    for lead in range(1, max_horizon + 1):
                        forecast_month = forecast_origin + pd.DateOffset(months=lead)
                        next_features = feature_builder.next_row(
                            recursive_values,
                            forecast_month,
                        )
                        estimate = max(
                            0,
                            float(model.predict(next_features[FEATURES])[0]),
                        )
                        if not np.isfinite(estimate):
                            raise ValueError(
                                f"Prediccion no finita: {category}, {model_name}"
                            )

                        recursive_values.append(estimate)
                        for horizon in self.horizons:
                            if lead > horizon:
                                continue

                            actual = float(
                                category_features.iloc[cutoff + lead - 1]["unidades"]
                            )
                            records.append(
                                {
                                    "categoria": category,
                                    "modelo": model_name,
                                    "horizonte": horizon,
                                    "origen": forecast_origin,
                                    "mes": forecast_month,
                                    "paso": lead,
                                    "real": actual,
                                    "estimado": estimate,
                                    "entrenamiento_hasta": forecast_origin,
                                }
                            )

                # Baseline: repetir el último valor conocido para cada paso.
                for horizon in self.horizons:
                    for lead in range(1, horizon + 1):
                        actual = float(
                            category_features.iloc[cutoff + lead - 1]["unidades"]
                        )
                        records.append(
                            {
                                "categoria": category,
                                "modelo": "naive_last",
                                "horizonte": horizon,
                                "origen": forecast_origin,
                                "mes": forecast_origin + pd.DateOffset(months=lead),
                                "paso": lead,
                                "real": actual,
                                "estimado": known_values[-1],
                                "entrenamiento_hasta": forecast_origin,
                            }
                        )

        predictions = pd.DataFrame(records)
        summary = []
        for (category, model_name, horizon), group in predictions.groupby(
            ["categoria", "modelo", "horizonte"]
        ):
            summary.append(
                {
                    "categoria": category,
                    "modelo": model_name,
                    "horizonte": horizon,
                    "origenes": group["origen"].nunique(),
                    "observaciones": len(group),
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )

        by_step = []
        for (category, model_name, horizon, step), group in predictions.groupby(
            ["categoria", "modelo", "horizonte", "paso"]
        ):
            by_step.append(
                {
                    "categoria": category,
                    "modelo": model_name,
                    "horizonte": horizon,
                    "paso": step,
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )

        logger.info(
            "Recursive backtest complete: %d predictions",
            len(predictions),
        )
        return predictions, pd.DataFrame(summary), pd.DataFrame(by_step)

    @ErrorLogging.log_errors("Exporting recursive backtest")
    def export(self, features, output="output", models=None):
        """Ejecuta el backtest y guarda sus tres tablas de resultados."""
        predictions, summary, by_step = self.run(features, models)
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)

        predictions.to_csv(
            output_path / "backtest_recursivo_predicciones.csv",
            index=False,
        )
        summary.to_csv(
            output_path / "backtest_recursivo_metricas.csv",
            index=False,
        )
        by_step.to_csv(
            output_path / "backtest_recursivo_por_paso.csv",
            index=False,
        )

        logger.info("Recursive backtest results saved to %s", output_path)
        return predictions, summary, by_step
