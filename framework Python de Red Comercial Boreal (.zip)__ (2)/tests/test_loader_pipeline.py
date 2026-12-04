import pandas as pd
import pytest
from boreal.data_loader import DataLoader
from boreal.pipeline import Pipeline
from boreal.config import Config

def test_csv_loader(tmp_path):
    file=tmp_path/'ventas.csv'
    pd.DataFrame({'fecha':['2024-01-01'],'categoria':['A'],'unidades':[3]}).to_csv(file,index=False)
    assert DataLoader().load(file).iloc[0].unidades==3

def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):DataLoader().load(tmp_path/'missing.csv')

def test_unsupported_file(tmp_path):
    p=tmp_path/'ventas.txt';p.write_text('x')
    with pytest.raises(ValueError,match='Formato no soportado'):DataLoader().load(p)

def test_pipeline_end_to_end(tmp_path):
    dates=pd.date_range('2022-01-01',periods=30,freq='MS')
    file=tmp_path/'ventas.csv'
    pd.DataFrame({'fecha':dates,'categoria':['Bebidas']*30,'unidades':range(100,130)}).to_csv(file,index=False)
    output=tmp_path/'output'
    forecast=Pipeline(Config(horizon=2,test_months=4)).run(file,output)
    assert len(forecast)==2
    for name in ['pronostico.csv','metricas.csv','demanda.png','errores.png','reporte_final.md']:
        assert (output/name).is_file()
