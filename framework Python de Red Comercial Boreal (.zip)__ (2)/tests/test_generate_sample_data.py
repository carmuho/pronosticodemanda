import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from boreal.Featurebuilder import FeatureBuilder
from boreal.cleaning import Cleaning
from boreal.quality import Quality
from boreal.recursive_backtesting import RecursiveBacktester
from generate_sample_data import (
    SampleDataConfig,
    generate_sample_data,
    save_sample_data,
)


def test_shape_schema_and_months():
    data = generate_sample_data(SampleDataConfig(months=36))

    assert data.shape == (144, 3)
    assert set(data.columns) == {"fecha", "categoria", "unidades"}
    assert data.groupby("categoria").size().eq(36).all()
    assert (data.unidades >= 0).all()
    assert Quality().check(data)["duplicados"] == 0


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
        )
    )
    report = Quality().check(data)

    assert report["duplicados"] > 0
    assert report["unidades_no_numericas_o_faltantes"] > 0

    cleaned = Cleaning().run(data)
    assert cleaned.unidades.notna().all()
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
