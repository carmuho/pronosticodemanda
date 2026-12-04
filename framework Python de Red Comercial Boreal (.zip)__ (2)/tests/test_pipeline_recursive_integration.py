import pandas as pd
from boreal.config import Config
from boreal.pipeline import Pipeline

def fixture(tmp_path,months=36):
    path=tmp_path/'historico.csv'
    pd.DataFrame({'fecha':pd.date_range('2022-01-01',periods=months,freq='MS'),
      'categoria':['Bebidas']*months,'unidades':range(100,100+months)}).to_csv(path,index=False)
    return path

def test_pipeline_exports_recursive_horizons(tmp_path):
    output=tmp_path/'resultados'
    forecast=Pipeline(Config(recursive_step=6)).run(fixture(tmp_path),output)
    assert len(forecast)==3
    for name in ['backtest_recursivo_predicciones.csv','backtest_recursivo_metricas.csv','backtest_recursivo_por_paso.csv']:
        assert (output/name).is_file()
    scores=pd.read_csv(output/'backtest_recursivo_metricas.csv')
    assert set(scores.horizonte)=={3,6}
    assert set(scores.modelo)=={'ridge','random_forest','naive_last'}

def test_pipeline_can_skip_recursive_backtest(tmp_path):
    output=tmp_path/'sin_backtesting'
    Pipeline(Config(enable_recursive_backtest=False)).run(fixture(tmp_path),output)
    assert (output/'pronostico.csv').exists()
    assert not (output/'backtest_recursivo_metricas.csv').exists()
