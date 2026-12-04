import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator,RegressorMixin
from boreal.Featurebuilder import FeatureBuilder
from boreal.recursive_backtesting import RecursiveBacktester

def historical(n=42):
    months=pd.date_range('2022-01-01',periods=n,freq='MS')
    return FeatureBuilder().build(pd.DataFrame([
        {'fecha':m,'categoria':cat,'unidades':base+2*i+(20 if m.month==12 else 0)}
        for cat,base in [('Abarrotes',100),('Bebidas',70)] for i,m in enumerate(months)]))

class LagOneModel(BaseEstimator,RegressorMixin):
    def fit(self,X,y):return self
    def predict(self,X):return X['lag1'].to_numpy()

class AddOneModel(BaseEstimator,RegressorMixin):
    def fit(self,X,y):return self
    def predict(self,X):return X['lag1'].to_numpy()+1

@pytest.mark.parametrize('horizon',[3,6])
def test_horizon_exactly_h_steps(horizon):
    pred,summary,steps=RecursiveBacktester(horizons=(horizon,),min_train=18,step=6).run(
        historical(),{'lag1':LagOneModel})
    assert set(pred.horizonte)=={horizon}
    assert pred.groupby(['categoria','origen','modelo']).size().eq(horizon).all()
    assert pred.paso.max()==horizon
    assert (pred.entrenamiento_hasta<pred.mes).all()
    assert np.isfinite(summary[['MAE','RMSE','R2','WAPE']].to_numpy()).all()
    assert len(steps)==2*horizon*2  # dos categorias, dos modelos (incluido baseline)

def test_recursive_predictions_use_previous_prediction_not_actual():
    pred,_,_=RecursiveBacktester(horizons=(6,),min_train=18,step=6).run(
        historical(),{'plus_one':AddOneModel})
    subset=pred[(pred.modelo=='plus_one') & (pred.categoria=='Abarrotes')]
    for _,group in subset.groupby('origen'):
        estimates=group.sort_values('paso').estimado.to_numpy()
        assert np.allclose(np.diff(estimates),1)

def test_future_changes_do_not_affect_prior_origin_forecasts():
    features=historical()
    engine=RecursiveBacktester(horizons=(3,6),min_train=18,step=6)
    a,_,_=engine.run(features,{'plus_one':AddOneModel})
    changed=features.copy()
    changed.loc[changed.mes==changed.mes.max(),'unidades']+=10000
    b,_,_=engine.run(changed,{'plus_one':AddOneModel})
    pd.testing.assert_frame_equal(a,b)

def test_baseline_repeats_last_observation():
    features=historical()
    pred,_,_=RecursiveBacktester(horizons=(3,6),min_train=18,step=6).run(
        features,{'lag1':LagOneModel})
    for (cat,origin),group in pred[pred.modelo=='naive_last'].groupby(['categoria','origen']):
        expected=features[(features.categoria==cat)&(features.mes==origin)].unidades.iloc[0]
        assert (group.estimado==expected).all()

def test_horizon_metrics_and_export(tmp_path):
    pred,summary,steps=RecursiveBacktester(horizons=(3,6),min_train=18,step=6).export(
        historical(),tmp_path,{'lag1':LagOneModel})
    assert set(summary.horizonte)=={3,6}
    assert set(steps.paso)==set(range(1,7))
    for name in ['backtest_recursivo_predicciones.csv','backtest_recursivo_metricas.csv','backtest_recursivo_por_paso.csv']:
        assert (tmp_path/name).is_file()

@pytest.mark.parametrize('kwargs',[{'horizons':(0,3)},{'horizons':()},{'min_train':2},{'step':0}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):RecursiveBacktester(**kwargs)

def test_missing_month_rejected():
    x=historical()
    x=x[~((x.categoria=='Bebidas')&(x.mes==x[x.categoria=='Bebidas'].mes.iloc[12]))]
    with pytest.raises(ValueError,match='meses faltantes'):
        RecursiveBacktester().run(x,{'lag1':LagOneModel})

def test_short_history_rejected():
    with pytest.raises(ValueError,match='Historial insuficiente'):
        RecursiveBacktester(min_train=18,horizons=(6,)).run(historical(20),{'lag1':LagOneModel})
