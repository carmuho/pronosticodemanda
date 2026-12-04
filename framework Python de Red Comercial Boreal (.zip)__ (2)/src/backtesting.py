"""Backtesting de origen movil, con entrenamiento solo en el pasado."""

import logging

import pandas as pd

from .Featurebuilder import FEATURES
from .evaluation import Evaluation
from .errors import ErrorLogging
from .modeling import Modeling

logger = logging.getLogger(__name__)


class HistoricalBacktester:
    @ErrorLogging.log_errors("Initializing historical backtester")
    def __init__(self, min_train=18, step=1):
        if min_train < 6 or step < 1:
            raise ValueError("min_train >= 6 y step >= 1")
        self.min_train = min_train
        self.step = step

    @ErrorLogging.log_errors("Running historical backtest")
    def run(self, features, models=None):
        """Compara modelos con una ventana de entrenamiento creciente."""
        logger.info("Running historical backtest for %d rows", len(features))
        factories = models or Modeling().factories
        records = []

        for category, group in features.groupby("categoria"):
            group = group.sort_values("mes").reset_index(drop=True)
            if group["mes"].duplicated().any():
                raise ValueError("Meses duplicados en una categoria")
            if len(group) <= self.min_train:
                raise ValueError(f"Historial insuficiente: {category}")

            # Cada corte entrena con el pasado y reserva el siguiente mes para evaluar.
            for cutoff in range(self.min_train, len(group), self.step):
                train = group.iloc[:cutoff]
                test = group.iloc[cutoff : cutoff + 1]
                actual = float(test["unidades"].iloc[0])
                month = test["mes"].iloc[0]
                training_end = train["mes"].max()

                # El baseline repite el rezago 1, disponible al momento del pronostico.
                baseline = float(test["lag1"].iloc[0])
                records.append(
                    {
                        "categoria": category,
                        "mes": month,
                        "modelo": "naive_lag1",
                        "real": actual,
                        "estimado": baseline,
                        "entrenamiento_hasta": training_end,
                    }
                )

                for name, factory in factories.items():
                    model = factory()
                    model.fit(train[FEATURES], train["unidades"])
                    prediction = float(model.predict(test[FEATURES])[0])
                    prediction = max(0, prediction)
                    records.append(
                        {
                            "categoria": category,
                            "mes": month,
                            "modelo": name,
                            "real": actual,
                            "estimado": prediction,
                            "entrenamiento_hasta": training_end,
                        }
                    )

        predictions = pd.DataFrame(records)
        summary = []
        for (category, model_name), group in predictions.groupby(
            ["categoria", "modelo"]
        ):
            summary.append(
                {
                    "categoria": category,
                    "modelo": model_name,
                    "periodos": len(group),
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )

        logger.info("Historical backtest complete: %d predictions", len(predictions))
        return predictions, pd.DataFrame(summary)
