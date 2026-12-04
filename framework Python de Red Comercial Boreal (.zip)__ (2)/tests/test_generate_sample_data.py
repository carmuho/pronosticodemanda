import pandas as pd
import pytest
from boreal.generate_sample_data import SampleDataConfig, generate_sample_data, save_sample_data
from boreal.quality import Quality
from boreal.cleaning import Cleaning
from boreal.Featurebuilder import FeatureBuilder
from boreal.recursive_backtesting import RecursiveBacktester
from sklearn.dummy import DummyRegressor

def test_shape_schema_and_months():
    df=generate_sample_data(SampleDataConfig(months=36))
    assert df.shape==(144,3)
    assert set(df.columns)=={'fecha','categoria','unidades'}
    assert df.groupby('categoria').size().eq(36).all()
    assert (df.unidades>=0).all()
    assert Quality().check(df)['duplicados']==0

def test_seed_reproducibility_and_variation():
    cfg=SampleDataConfig(seed=123)
    pd.testing.assert_frame_equal(generate_sample_data(cfg),generate_sample_data(cfg))
    assert not generate_sample_data(cfg).equals(generate_sample_data(SampleDataConfig(seed=124)))

def test_injected_quality_problems():
    df=generate_sample_data(SampleDataConfig(missing_rate=.05,duplicate_rate=.05,outlier_rate=.05))
    report=Quality().check(df)
    assert report['duplicados']>0 and report['unidades_no_numericas_o_faltantes']>0
    cleaned=Cleaning().run(df)
    assert cleaned.unidades.notna().all()
    assert cleaned.atipico.any()

def test_output_formats(tmp_path):
    for suffix in ('.csv','.xlsx'):
        path=save_sample_data(tmp_path/f'demo{suffix}',SampleDataConfig(months=30))
        assert path.exists()
    with pytest.raises(ValueError,match='Formato'):
        save_sample_data(tmp_path/'demo.txt')

def test_parquet_output_when_dependency_available(tmp_path):
    try:
        import pyarrow  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f'pyarrow no disponible: {exc}')
    assert save_sample_data(tmp_path/'demo.parquet',SampleDataConfig(months=30)).exists()

@pytest.mark.parametrize('kwargs',[{'months':20},{'seed':-1},{'start':'2022-01-15'},
    {'missing_rate':1},{'duplicate_rate':-0.1},{'outlier_rate':1.5},{'noise':-1}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):SampleDataConfig(**kwargs)

def test_generated_data_works_with_recursive_backtest():
    df=generate_sample_data(SampleDataConfig(months=36))
    df['fecha']=pd.to_datetime(df.fecha)
    features=FeatureBuilder().build(Cleaning().run(df))
    pred,metrics,steps=RecursiveBacktester(min_train=18,step=6).run(
        features,{'dummy':lambda:DummyRegressor()})
    assert set(metrics.horizonte)=={3,6}
    assert not pred.empty and not steps.empty
