import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .errors import ErrorLogging


class Evaluation:
    @ErrorLogging.log_errors("Calculating evaluation metrics")
    def metrics(self, y, predictions):
        """Calcula MAE, RMSE, R2 y WAPE para valores reales y estimados."""
        if len(y) == 0 or len(y) != len(predictions):
            raise ValueError("Series vacias o de diferente longitud")

        actual = np.asarray(y, dtype=float)
        estimated = np.asarray(predictions, dtype=float)
        if not np.isfinite(actual).all() or not np.isfinite(estimated).all():
            raise ValueError("Metricas requieren valores finitos")

        mae = mean_absolute_error(actual, estimated)
        rmse = np.sqrt(mean_squared_error(actual, estimated))
        r2 = r2_score(actual, estimated)

        absolute_error = np.sum(np.abs(actual - estimated))
        total_actual = np.sum(np.abs(actual))
        # El mínimo evita dividir entre cero cuando la demanda real total es cero.
        wape = 100 * absolute_error / max(total_actual, 1e-9)

        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "WAPE": wape,
        }
