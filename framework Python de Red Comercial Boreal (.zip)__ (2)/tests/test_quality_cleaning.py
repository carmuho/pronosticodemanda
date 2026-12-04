import pandas as pd
import pytest
from boreal.quality import Quality
from boreal.cleaning import Cleaning

def sample():
    return pd.DataFrame({'fecha':['2024-01-01','2024-01-01','2024-02-01','mala','2024-03-01'],
      'categoria':[' bebidas ',' bebidas ','Bebidas','Bebidas','Bebidas'],
      'unidades':[10,10,-4,5,None]})

def test_quality_audit():
    q=Quality().check(sample())
    assert q['duplicados']==1 and q['fechas_invalidas']==1 and q['unidades_negativas']==1

def test_missing_columns():
    with pytest.raises(ValueError,match='Faltan columnas'):Quality().check(pd.DataFrame({'fecha':[1]}))

def test_empty_input():
    with pytest.raises(ValueError,match='vacio'):Quality().check(pd.DataFrame(columns=['fecha','categoria','unidades']))

def test_cleaning_normalizes_and_imputes():
    result=Cleaning().run(sample())
    assert len(result)==3
    assert set(result.categoria)=={'Bebidas'}
    assert result.unidades.notna().all() and (result.unidades>=0).all()
    assert result.unidades.tolist()==[10,10,10]

def test_cleaning_removes_non_finite():
    df=pd.DataFrame({'fecha':['2024-01-01','2024-02-01'],'categoria':['A','A'],'unidades':[5,float('inf')]})
    assert Cleaning().run(df).unidades.tolist()==[5,5]
