import logging

import numpy as np
import pandas as pd

from .errors import ErrorLogging

logger = logging.getLogger(__name__)


class Cleaning:
    @ErrorLogging.log_errors("Cleaning input data")
    def run(self, df):
        """Normaliza ventas, marca atipicos e imputa unidades faltantes."""
        logger.info("Cleaning %d input rows", len(df))

        # Trabajar sobre una copia evita modificar el DataFrame recibido.
        cleaned = df.copy().drop_duplicates()
        cleaned["fecha"] = pd.to_datetime(cleaned["fecha"], errors="coerce")
        cleaned["categoria"] = (
            cleaned["categoria"].astype("string").str.strip().str.title()
        )
        cleaned["unidades"] = pd.to_numeric(cleaned["unidades"], errors="coerce")

        # Fechas y categorías inválidas no se pueden usar en el pronóstico.
        cleaned = cleaned.dropna(subset=["fecha", "categoria"])
        cleaned = cleaned[cleaned["categoria"].ne("")].copy()

        # Valores infinitos o negativos se consideran faltantes para imputarlos.
        invalid_units = ~np.isfinite(cleaned["unidades"]) | (cleaned["unidades"] < 0)
        cleaned.loc[invalid_units, "unidades"] = np.nan

        # Se detectan atípicos antes de imputar; el umbral es 3 IQR por categoría.
        cleaned["atipico"] = False
        for category, group in cleaned.groupby("categoria"):
            first_quartile = group["unidades"].quantile(0.25)
            third_quartile = group["unidades"].quantile(0.75)
            interquartile_range = third_quartile - first_quartile

            if pd.notna(interquartile_range):
                lower_bound = max(0, first_quartile - 3 * interquartile_range)
                upper_bound = third_quartile + 3 * interquartile_range
                is_outlier = (
                    group["unidades"].gt(upper_bound)
                    | group["unidades"].lt(lower_bound)
                ).fillna(False)
                cleaned.loc[group.index, "atipico"] = is_outlier

        # Imputar por categoría conserva diferencias entre sus niveles de venta.
        category_medians = cleaned.groupby("categoria")["unidades"].transform("median")
        cleaned["unidades"] = cleaned["unidades"].fillna(category_medians)
        result = cleaned.dropna(subset=["unidades"])

        logger.info("Cleaning complete: %d rows retained", len(result))
        return result
