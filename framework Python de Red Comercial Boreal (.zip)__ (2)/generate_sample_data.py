"""Generador reproducible de ventas sinteticas para probar el framework.

Los datos no corresponden a ventas reales de Red Comercial Boreal.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


CATEGORY_BASE = {
    "Abarrotes": 500,
    "Bebidas": 350,
    "Limpieza": 280,
    "Cuidado Personal": 220,
}


@dataclass(frozen=True)
class SampleDataConfig:
    """Parametros para generar datos reproducibles y anomalías opcionales."""

    start: str = "2022-01-01"
    months: int = 48
    seed: int = 42
    noise: float = 0.08
    trend: float = 0.004
    seasonal_amplitude: float = 0.15
    missing_rate: float = 0.5
    duplicate_rate: float = 0.10
    outlier_rate: float = 0.20

    def __post_init__(self):
        if type(self.months) is not int or self.months < 27:
            raise ValueError(
                "months debe ser entero >= 27 para permitir backtesting de 6 meses"
            )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed debe ser un entero no negativo")

        for name in ("noise", "seasonal_amplitude"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} debe estar entre 0 y 1")
        if not np.isfinite(self.trend) or self.trend < -0.01 or self.trend > 0.1:
            raise ValueError("trend debe estar entre -0.01 y 0.1")

        for name in ("missing_rate", "duplicate_rate", "outlier_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(
                    f"{name} debe estar entre 0 (inclusive) y 1 (exclusivo)"
                )

        try:
            timestamp = pd.Timestamp(self.start)
        except (ValueError, TypeError) as exc:
            raise ValueError("start debe ser una fecha valida") from exc
        if timestamp.day != 1:
            raise ValueError("start debe ser el primer dia del mes")


def generate_sample_data(config: SampleDataConfig | None = None) -> pd.DataFrame:
    """Genera una fila por categoria/mes, con tendencia, estacionalidad y ruido.

    Faltantes y outliers son anomalías opcionales para probar limpieza.
    Duplicados se agregan después, para probar deduplicación.
    """
    settings = config or SampleDataConfig()
    rng = np.random.default_rng(settings.seed)
    months = pd.date_range(settings.start, periods=settings.months, freq="MS")
    rows = []
    for category, baseline in CATEGORY_BASE.items():
        for month_index, month in enumerate(months):
            seasonal_factor = 1 + settings.seasonal_amplitude * np.sin(
                2 * np.pi * (month.month - 1) / 12
            )
            holiday_factor = 1.25 if month.month == 12 else 1.0
            trend_factor = 1 + settings.trend * month_index
            noise_factor = rng.lognormal(0, settings.noise)
            units = max(
                0,
                int(
                    round(
                        baseline
                        * seasonal_factor
                        * holiday_factor
                        * trend_factor
                        * noise_factor
                    )
                ),
            )
            rows.append(
                {
                    "fecha": month.strftime("%Y-%m-%d"),
                    "categoria": category,
                    "unidades": units,
                }
            )

    data = pd.DataFrame(rows)
    row_count = len(data)

    # Las anomalías se eligen de forma reproducible y sin repetir filas
    # dentro de cada tipo de alteración.
    if settings.outlier_rate:
        indices = rng.choice(
            row_count, size=int(row_count * settings.outlier_rate), replace=False
        )
        data.loc[indices, "unidades"] *= 5
    if settings.missing_rate:
        indices = rng.choice(
            row_count, size=int(row_count * settings.missing_rate), replace=False
        )
        data["unidades"] = data["unidades"].astype(float)
        data.loc[indices, "unidades"] = np.nan
    if settings.duplicate_rate:
        indices = rng.choice(
            row_count, size=int(row_count * settings.duplicate_rate), replace=False
        )
        data = pd.concat([data, data.iloc[indices]], ignore_index=True)

    return data


def save_sample_data(
    path: str | Path = "data/ventas_demo.csv",
    config: SampleDataConfig | None = None,
) -> Path:
    """Genera los datos y los guarda en CSV, Excel o Parquet."""
    destination = Path(path)
    file_format = destination.suffix.lower()
    if file_format not in (".csv", ".xlsx", ".parquet"):
        raise ValueError("Formato de salida no soportado; use CSV, XLSX o Parquet")

    destination.parent.mkdir(parents=True, exist_ok=True)
    data = generate_sample_data(config)
    if file_format == ".csv":
        data.to_csv(destination, index=False)
    elif file_format == ".xlsx":
        data.to_excel(destination, index=False)
    else:
        data.to_parquet(destination, index=False)

    return destination


def main(argv=None):
    """Punto de entrada para usar el generador desde la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Generar datos sinteticos para pronostico de ventas"
    )
    parser.add_argument("--output", default="data/ventas_demo.csv")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--months", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--missing-rate", type=float, default=0.0)
    parser.add_argument("--duplicate-rate", type=float, default=0.0)
    parser.add_argument("--outlier-rate", type=float, default=0.0)
    args = parser.parse_args(argv)
    config = SampleDataConfig(
        start=args.start,
        months=args.months,
        seed=args.seed,
        noise=args.noise,
        missing_rate=args.missing_rate,
        duplicate_rate=args.duplicate_rate,
        outlier_rate=args.outlier_rate,
    )
    path = save_sample_data(args.output, config)
    print(f"Datos sinteticos guardados en {path}")


if __name__ == "__main__":
    main()
