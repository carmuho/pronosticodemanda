import logging

import numpy as np
import pandas as pd

from .errors import ErrorLogging

logger = logging.getLogger(__name__)

FEATURES = [
    "lag1",
    "lag2",
    "lag3",
    "promedio3",
    "sin_mes",
    "cos_mes",
    "tendencia",
]


class FeatureBuilder:
    """Construye las variables temporales utilizadas por los modelos."""

    FEATURES = FEATURES

    @ErrorLogging.log_errors("Building model features")
    def build(self, df):
        """Agrega las ventas por mes y genera las características por categoría."""
        logger.info("Building features from %d cleaned rows", len(df))
        if df.empty:
            raise ValueError("No hay registros limpios para generar caracteristicas")

        # Consolidar primero las ventas para que cada fila represente un mes.
        monthly_sales = (
            df.assign(mes=df["fecha"].dt.to_period("M").dt.to_timestamp())
            .groupby(["categoria", "mes"], as_index=False)["unidades"]
            .sum()
        )
        feature_frames = []

        for _, category_history in monthly_sales.groupby("categoria"):
            category_history = category_history.sort_values("mes").copy()

            # Los rezagos y el promedio solo usan observaciones anteriores al mes.
            for lag in range(1, 4):
                category_history[f"lag{lag}"] = category_history["unidades"].shift(lag)
            category_history["promedio3"] = (
                category_history["unidades"].shift().rolling(3).mean()
            )

            # Codificar el mes en forma cíclica conserva la cercanía entre dic. y ene.
            month_of_year = category_history["mes"].dt.month
            category_history["sin_mes"] = np.sin(2 * np.pi * month_of_year / 12)
            category_history["cos_mes"] = np.cos(2 * np.pi * month_of_year / 12)
            category_history["tendencia"] = (
                category_history["mes"].dt.year * 12 + month_of_year
            )
            feature_frames.append(category_history)

        # Las primeras tres filas carecen de historial suficiente para los rezagos.
        result = (
            pd.concat(feature_frames)
            .dropna()
            .reset_index(drop=True)
        )
        if result.empty:
            raise ValueError(
                "Historial insuficiente para generar rezagos de tres meses"
            )

        logger.info("Feature building complete: %d rows", len(result))
        return result

    @ErrorLogging.log_errors("Building next-period features")
    def next_row(self, history, month):
        """Calcula las características del siguiente mes a partir del historial."""
        if len(history) < 3:
            raise ValueError("Se necesitan al menos 3 observaciones")

        recent_values = history[-3:]
        calendar_features = self._calendar_features(month)
        row = {
            "lag1": recent_values[-1],
            "lag2": recent_values[-2],
            "lag3": recent_values[-3],
            "promedio3": np.mean(recent_values),
            **calendar_features,
        }
        return pd.DataFrame([row])

    @staticmethod
    def _calendar_features(month):
        """Devuelve codificación estacional y tendencia para un mes."""
        month_number = month.month
        return {
            "sin_mes": np.sin(2 * np.pi * month_number / 12),
            "cos_mes": np.cos(2 * np.pi * month_number / 12),
            "tendencia": month.year * 12 + month_number,
        }
