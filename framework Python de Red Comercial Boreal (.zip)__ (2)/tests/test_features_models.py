import numpy as np
import pandas as pd
import pytest
from boreal.Featurebuilder import FeatureBuilder,FEATURES
from boreal.modeling import Modeling
from boreal.evaluation import Evaluation
from boreal.config import Config

def history(n=30):
    dates=pd.date_range('2022-01-01',periods=n,freq='MS')
    return pd.DataFrame({'fecha':dates,'categoria':['A']*n,'unidades':np.arange(n)+50})

def test_features_are_lagged_without_target_leakage():
    features=FeatureBuilder().build(history())
    assert len(features)==27
    first=features.iloc[0]
    assert first.lag1==52 and first.lag2==51 and first.lag3==50 and first.promedio3==51
    assert all(c in features for c in FEATURES)

def test_insufficient_history():
    with pytest.raises(ValueError,match='Historial insuficiente'):FeatureBuilder().build(history(2))

def test_model_predictions_and_metrics():
    scores,pred,actual=Modeling().run(FeatureBuilder().build(history()),horizon=2,test_months=4)
    assert len(scores)==2 and len(pred)==2 and len(actual)==8
    assert (pred.unidades_pronosticadas>=0).all()
    assert set(['MAE','RMSE','R2','WAPE']).issubset(scores.columns)

def test_metrics_perfect_predictions():
    m=Evaluation().metrics([2,4,6],[2,4,6])
    assert m['MAE']==0 and m['RMSE']==0 and m['R2']==1 and m['WAPE']==0

def test_metrics_invalid_lengths():
    with pytest.raises(ValueError):Evaluation().metrics([1,2],[1])

@pytest.mark.parametrize('kwargs',[{'horizon':0},{'test_months':1},{'horizon':True}])
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):Config(**kwargs)
