import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .errors import ErrorLogging
from .evaluation import Evaluation
from .Featurebuilder import FEATURES, FeatureBuilder

logger = logging.getLogger(__name__)


class Modeling:
    """Evalúa modelos y genera pronósticos para cada categoría."""

    def __init__(self):
        self.factories = {
            "ridge": lambda: make_pipeline(
                StandardScaler(),
                Ridge(alpha=10),
            ),
            "random_forest": lambda: RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                min_samples_leaf=2,
            ),
        }

    @ErrorLogging.log_errors("Training models and generating forecasts")
    def run(self, df, horizon=3, test_months=6):
        """Evalúa modelos y genera pronosticos futuros para cada categoría."""
        if horizon < 1 or test_months < 2:
            raise ValueError("Horizonte o periodo de prueba invalido")
        if df.empty:
            raise ValueError("No hay datos para entrenar")

        logger.info("Training models for %d feature rows", len(df))
        metrics = []
        forecasts = []
        actuals = []
        feature_builder = FeatureBuilder()

        for category, category_data in df.groupby("categoria"):
            category_data = category_data.sort_values("mes").reset_index(drop=True)
            if len(category_data) < test_months + 12:
                raise ValueError(f"Historial insuficiente: {category}")

            # Reservar los últimos meses permite evaluar sin entrenar con el futuro.
            training_data = category_data.iloc[:-test_months]
            test_data = category_data.iloc[-test_months:]
            trained_models = []

            for model_name, model_factory in self.factories.items():
                model = model_factory()
                model.fit(training_data[FEATURES], training_data["unidades"])
                predictions = np.maximum(
                    0,
                    model.predict(test_data[FEATURES]),
                )
                score = Evaluation().metrics(
                    test_data["unidades"],
                    predictions,
                )
                metrics.append(
                    {
                        "categoria": category,
                        "modelo": model_name,
                        **score,
                    }
                )
                trained_models.append(
                    (score["MAE"], model_name, model_factory)
                )

                for (_, row), prediction in zip(
                    test_data.iterrows(),
                    predictions,
                ):
                    actuals.append(
                        {
                            "categoria": category,
                            "mes": str(row["mes"].date()),
                            "modelo": model_name,
                            "real": row["unidades"],
                            "estimado": float(prediction),
                        }
                    )

            # Elegir por MAE y reentrenar con todo el historial disponible.
            _, best_model_name, best_model_factory = min(
                trained_models,
                key=lambda model_result: model_result[0],
            )
            best_model = best_model_factory()
            best_model.fit(category_data[FEATURES], category_data["unidades"])

            history = list(category_data["unidades"])
            forecast_month = category_data["mes"].max()

            # Cada predicción alimenta el rezago del siguiente paso.
            for step in range(1, horizon + 1):
                forecast_month += pd.DateOffset(months=1)
                next_features = feature_builder.next_row(history, forecast_month)
                prediction = max(
                    0,
                    float(best_model.predict(next_features[FEATURES])[0]),
                )
                history.append(prediction)
                forecasts.append(
                    {
                        "categoria": category,
                        "mes": str(forecast_month.date()),
                        "unidades_pronosticadas": round(prediction, 2),
                        "modelo": best_model_name,
                    }
                )

        logger.info("Modeling complete: %d forecast rows", len(forecasts))
        return (
            pd.DataFrame(metrics),
            pd.DataFrame(forecasts),
            pd.DataFrame(actuals),
        )
