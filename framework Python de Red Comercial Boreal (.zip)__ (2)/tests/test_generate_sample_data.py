import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.Featurebuilder import FeatureBuilder
from src.cleaning import Cleaning
from src.quality import Quality
from src.recursive_backtesting import RecursiveBacktester
from generate_sample_data import (
    SampleDataConfig,
    generate_sample_data,
    main,
    save_sample_data,
)


def test_shape_schema_and_months():
    config = SampleDataConfig(
        months=36,
        missing_rate=0,
        duplicate_rate=0,
        outlier_rate=0,
        invalid_category_rate=0,
        invalid_date_rate=0,
    )
    data = generate_sample_data(config)
    expected_dates = pd.date_range(
        config.start,
        periods=config.months,
        freq="MS",
    )
    last_day = expected_dates[-1] + pd.offsets.MonthEnd(0)
    expected_day_count = (last_day - expected_dates[0]).days + 1

    assert data.shape == (expected_day_count * 4, 3)
    assert set(data.columns) == {"fecha", "categoria", "unidades"}
    assert data.groupby("categoria").size().eq(expected_day_count).all()
    for _, category_data in data.groupby("categoria"):
        dates = pd.to_datetime(category_data["fecha"])
        assert dates.diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert (data.unidades >= 0).all()
    assert Quality().check(data)["duplicados"] == 0


def test_daily_units_keep_monthly_volume_scale():
    config = SampleDataConfig(
        months=27,
        noise=0,
        trend=0,
        seasonal_amplitude=0,
        missing_rate=0,
        duplicate_rate=0,
        outlier_rate=0,
        invalid_category_rate=0,
        invalid_date_rate=0,
    )
    data = generate_sample_data(config)
    first_month = data[
        (data["categoria"] == "Abarrotes")
        & (data["fecha"].str.startswith("2022-01"))
    ]

    # El redondeo diario permite una diferencia menor a medio día de volumen.
    assert abs(first_month["unidades"].sum() - 500) <= 16


def test_cli_can_generate_invalid_categories(tmp_path):
    output_path = tmp_path / "daily_sales.csv"
    main(
        [
            "--output",
            str(output_path),
            "--months",
            "27",
            "--missing-rate",
            "0",
            "--duplicate-rate",
            "0",
            "--outlier-rate",
            "0",
            "--invalid-category-rate",
            "0.05",
            "--invalid-date-rate",
            "0.05",
        ]
    )

    data = pd.read_csv(output_path)
    assert Quality().check(data)["categorias_invalidas"] > 0
    assert Quality().check(data)["fechas_invalidas"] > 0


def test_seed_reproducibility_and_variation():
    config = SampleDataConfig(seed=123)
    first = generate_sample_data(config)
    second = generate_sample_data(config)

    pd.testing.assert_frame_equal(first, second)
    different_seed = generate_sample_data(SampleDataConfig(seed=124))
    assert not first.equals(different_seed)


def test_injected_quality_problems():
    data = generate_sample_data(
        SampleDataConfig(
            missing_rate=0.05,
            duplicate_rate=0.05,
            outlier_rate=0.05,
            invalid_category_rate=0.05,
            invalid_date_rate=0.05,
        )
    )
    report = Quality().check(data)

    assert report["duplicados"] > 0
    assert report["unidades_no_numericas_o_faltantes"] > 0
    assert report["categorias_invalidas"] > 0
    assert report["fechas_invalidas"] > 0
    assert data["categoria"].isna().any()
    assert data["categoria"].eq("").any()
    assert data["fecha"].isna().any()
    assert data["fecha"].eq("fecha-invalida").any()

    cleaned = Cleaning().run(data)
    assert cleaned.fecha.notna().all()
    assert cleaned.unidades.notna().all()
    assert cleaned.categoria.notna().all()
    assert cleaned.categoria.str.strip().ne("").all()
    assert cleaned.atipico.any()


def test_output_formats(tmp_path):
    for suffix in (".csv", ".xlsx"):
        path = save_sample_data(
            tmp_path / f"demo{suffix}",
            SampleDataConfig(months=30),
        )
        assert path.exists()

    with pytest.raises(ValueError, match="Formato"):
        save_sample_data(tmp_path / "demo.txt")


def test_parquet_output_when_dependency_available(tmp_path):
    # Parquet support is optional, so skip this case when pyarrow is unavailable.
    try:
        import pyarrow  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"pyarrow no disponible: {exc}")

    output_path = save_sample_data(
        tmp_path / "demo.parquet",
        SampleDataConfig(months=30),
    )
    assert output_path.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"months": 20},
        {"seed": -1},
        {"start": "2022-01-15"},
        {"missing_rate": 1},
        {"duplicate_rate": -0.1},
        {"outlier_rate": 1.5},
        {"noise": -1},
        {"invalid_category_rate": 1},
        {"invalid_date_rate": 1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SampleDataConfig(**kwargs)


def test_generated_data_works_with_recursive_backtest():
    data = generate_sample_data(SampleDataConfig(months=36))
    data["fecha"] = pd.to_datetime(data.fecha)
    features = FeatureBuilder().build(Cleaning().run(data))

    predictions, metrics, steps = RecursiveBacktester(
        min_train=18,
        step=6,
    ).run(features, {"dummy": lambda: DummyRegressor()})

    assert set(metrics.horizonte) == {3, 6}
    assert not predictions.empty
    assert not steps.empty
