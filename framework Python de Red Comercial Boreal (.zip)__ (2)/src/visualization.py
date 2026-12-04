import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
        
import matplotlib

# Selecciona un backend sin interfaz grafica antes de importar pyplot.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .errors import ErrorLogging

logger = logging.getLogger(__name__)


class Visualization:
    @ErrorLogging.log_errors("Creating forecast visualizations")
    def plot(
        self,
        history: pd.DataFrame,
        metrics: pd.DataFrame,
        folder: Path,
    ) -> None:
        """Genera y guarda la demanda historica y el error por modelo."""
        logger.info("Creating forecast visualizations in %s", folder)
        self._plot_demand(history, folder)
        self._plot_model_errors(metrics, folder)
        logger.info("Forecast visualizations saved to %s", folder)

    def _plot_demand(self, history: pd.DataFrame, folder: Path) -> None:
        """Grafica la demanda mensual de cada categoria."""
        self._save_plot(
            data=history,
            x="mes",
            y="unidades",
            hue="categoria",
            title="Demanda por categoria",
            output_path=folder / "demanda.png",
            plot_function=sns.lineplot,
        )

    def _plot_model_errors(self, metrics: pd.DataFrame, folder: Path) -> None:
        """Compara el MAE de los modelos para cada categoria."""
        self._save_plot(
            data=metrics,
            x="categoria",
            y="MAE",
            hue="modelo",
            title="Error por modelo",
            output_path=folder / "errores.png",
            plot_function=sns.barplot,
        )

    @staticmethod
    def _save_plot(
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: str,
        title: str,
        output_path: Path,
        plot_function: Callable[..., Any],
    ) -> None:
        figure, axis = plt.subplots(figsize=(10, 5))
        try:
            plot_function(data=data, x=x, y=y, hue=hue, ax=axis)
            axis.set_title(title)
            axis.set_xlabel(x)
            axis.set_ylabel(y)
            figure.tight_layout()
            figure.savefig(output_path)
        finally:
            # Cerrar también ante fallos evita acumular figuras en memoria.
            plt.close(figure)

    def plot_predictions(self, predictions, folder):



        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        categories = sorted(predictions["categoria"].unique())

        fig, axes = plt.subplots(
            2, 2,
            figsize=(14, 9)
        )

        for ax, category in zip(axes.flatten(), categories):

            data = predictions[
                predictions["categoria"] == category
            ].copy()

            data["mes"] = pd.to_datetime(data["mes"])

            actual = data.drop_duplicates("mes")

            sns.lineplot(
                data=actual,
                x="mes",
                y="real",
                ax=ax,
                label="Ventas reales",
                color="black",
                marker="o"
            )

            sns.lineplot(
                data=data,
                x="mes",
                y="estimado",
                hue="modelo",
                style="modelo",
                markers=True,
                dashes=True,
                ax=ax
            )

            ax.set_title(category)
            ax.set_xlabel("Mes")
            ax.set_ylabel("Unidades vendidas")
            ax.tick_params(axis="x", rotation=30)

        fig.suptitle(
            "Comparación de ventas reales y pronosticadas",
            fontsize=16
        )

        fig.tight_layout()

        fig.savefig(
            folder / "real_vs_predicho.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)