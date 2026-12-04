"""Backtesting de origen movil, con entrenamiento solo en el pasado."""
import numpy as np
import pandas as pd
from .Featurebuilder import FEATURES
from .modeling import Modeling
from .evaluation import Evaluation

class HistoricalBacktester:
    def __init__(self,min_train=18,step=1):
        if min_train<6 or step<1:raise ValueError('min_train >= 6 y step >= 1')
        self.min_train=min_train
        self.step=step

    def run(self,features,models=None):
        factories=models or Modeling().factories
        records=[]
        for category,g in features.groupby('categoria'):
            g=g.sort_values('mes').reset_index(drop=True)
            if g.mes.duplicated().any():raise ValueError('Meses duplicados en una categoria')
            if len(g)<=self.min_train:raise ValueError(f'Historial insuficiente: {category}')
            for cutoff in range(self.min_train,len(g),self.step):
                train=g.iloc[:cutoff]
                test=g.iloc[cutoff:cutoff+1]
                y=float(test.unidades.iloc[0]);month=test.mes.iloc[0]
                baseline=float(test.lag1.iloc[0])
                records.append({'categoria':category,'mes':month,'modelo':'naive_lag1',
                                'real':y,'estimado':baseline,'entrenamiento_hasta':train.mes.max()})
                for name,factory in factories.items():
                    model=factory()
                    model.fit(train[FEATURES],train.unidades)
                    pred=max(0,float(model.predict(test[FEATURES])[0]))
                    records.append({'categoria':category,'mes':month,'modelo':name,
                                    'real':y,'estimado':pred,'entrenamiento_hasta':train.mes.max()})
        predictions=pd.DataFrame(records)
        rows=[]
        for (cat,name),g in predictions.groupby(['categoria','modelo']):
            rows.append({'categoria':cat,'modelo':name,'periodos':len(g),
                         **Evaluation().metrics(g.real,g.estimado)})
        return predictions,pd.DataFrame(rows)
