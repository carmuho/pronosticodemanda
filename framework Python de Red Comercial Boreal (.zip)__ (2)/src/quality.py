import logging

import numpy as np
import pandas as pd

from .errors import ErrorLogging

logger = logging.getLogger(__name__)

REQUIRED = ["fecha", "categoria", "unidades"]


class Quality:
    """Valida la estructura de entrada y resume problemas en los datos."""

    REQUIRED = REQUIRED

    @ErrorLogging.log_errors("Checking input data quality")
    def check(self, data):
        """Comprueba columnas y devuelve conteos sin modificar los datos."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Se requiere un DataFrame")

        missing_columns = sorted(set(self.REQUIRED) - set(data.columns))
        if missing_columns:
            raise ValueError(f"Faltan columnas: {missing_columns}")
        if data.empty:
            raise ValueError("El conjunto de datos esta vacio")

        # Coercionar solo para contar valores inválidos; no altera el DataFrame.
        parsed_dates = pd.to_datetime(data["fecha"], errors="coerce")
        numeric_units = pd.to_numeric(data["unidades"], errors="coerce")
        category_names = data["categoria"].astype("string").str.strip()
        invalid_categories = data["categoria"].isna() | category_names.eq("").fillna(
            True
        )

        # Los faltantes cuentan nulos originales; unidades también cuenta texto no numérico.
        report = {
            "filas": len(data),
            "duplicados": int(data.duplicated().sum()),
            "faltantes": data.isna().sum().to_dict(),
            "fechas_invalidas": int(parsed_dates.isna().sum()),
            "categorias_invalidas": int(invalid_categories.sum()),
            "unidades_no_numericas_o_faltantes": int(numeric_units.isna().sum()),
            "unidades_negativas": int((numeric_units < 0).sum()),
            "unidades_infinitas": int(np.isinf(numeric_units).sum()),
        }

        logger.info("Data quality check complete for %d rows", len(data))
        return report
    
