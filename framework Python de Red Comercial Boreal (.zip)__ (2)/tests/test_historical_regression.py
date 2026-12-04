"""Regresion historica: evita filtracion temporal y compara con baseline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from boreal.Featurebuilder import FeatureBuilder
from boreal.backtesting import HistoricalBacktester
from boreal.evaluation import Evaluation

def historical_series():
    dates=pd.date_range('2021-01-01',periods=40,freq='MS')
    rows=[]
    for cat,base in [('Abarrotes',150),('Bebidas',90)]:
        for i,date in enumerate(dates):
            units=base+2*i+(15 if date.month==12 else 0)
            rows.append((date,cat,units))
    return pd.DataFrame(rows,columns=['fecha','categoria','unidades'])

def test_rolling_backtest_no_future_training():
    x=FeatureBuilder().build(historical_series())
    pred,summary=HistoricalBacktester(min_train=18,step=3).run(x,{'dummy':lambda:DummyRegressor(strategy='mean')})
    assert (pred.entrenamiento_hasta<pred.mes).all()
    assert set(pred.modelo)=={'naive_lag1','dummy'}
    assert len(summary)==4
    assert (summary.periodos>0).all()

def test_historical_baseline_is_previous_month():
    x=FeatureBuilder().build(historical_series())
    pred,_=HistoricalBacktester(min_train=18).run(x,{'dummy':lambda:DummyRegressor()})
    naive=pred[pred.modelo=='naive_lag1']
    lookup=x.set_index(['categoria','mes'])
    for row in naive.itertuples():
        assert row.estimado==lookup.loc[(row.categoria,row.mes),'lag1']

def test_future_data_does_not_change_earlier_predictions():
    x=FeatureBuilder().build(historical_series())
    factories={'dummy':lambda:DummyRegressor(strategy='mean')}
    original,_=HistoricalBacktester(min_train=18).run(x,factories)
    changed=x.copy()
    latest=changed.mes.max()
    changed.loc[changed.mes==latest,'unidades']+=100000
    modified,_=HistoricalBacktester(min_train=18).run(changed,factories)
    a=original[original.mes<latest].reset_index(drop=True)
    b=modified[modified.mes<latest].reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b)

def test_regression_guardrails_against_baseline():
    x=FeatureBuilder().build(historical_series())
    _,summary=HistoricalBacktester(min_train=18,step=2).run(x)
    for cat,g in summary.groupby('categoria'):
        baseline=g.loc[g.modelo=='naive_lag1','MAE'].iloc[0]
        best=g.loc[g.modelo!='naive_lag1','MAE'].min()
        # Umbral demostrativo, no SLA: detectar degradaciones grandes.
        assert np.isfinite(best) and best<=baseline*5+1

def test_invalid_backtest_window():
    x=FeatureBuilder().build(historical_series())
    with pytest.raises(ValueError,match='Historial insuficiente'):
        HistoricalBacktester(min_train=100).run(x)

def test_metric_values_are_finite():
    x=FeatureBuilder().build(historical_series())
    _,summary=HistoricalBacktester(min_train=18).run(x)
    assert np.isfinite(summary[['MAE','RMSE','R2','WAPE']].to_numpy()).all()
