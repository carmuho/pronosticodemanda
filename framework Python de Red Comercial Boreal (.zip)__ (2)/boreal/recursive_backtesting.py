"""Backtesting recursivo a 3 y 6 meses, sin utilizar ventas futuras como rezagos."""
from pathlib import Path
import numpy as np
import pandas as pd
from .Featurebuilder import FEATURES, FeatureBuilder
from .modeling import Modeling
from .evaluation import Evaluation

class RecursiveBacktester:
    def __init__(self, horizons=(3, 6), min_train=18, step=3):
        if not horizons or any(type(h) is not int or h < 1 for h in horizons):
            raise ValueError('Los horizontes deben ser enteros positivos')
        if type(min_train) is not int or min_train < 6 or type(step) is not int or step < 1:
            raise ValueError('min_train >= 6 y step >= 1')
        self.horizons=tuple(sorted(set(horizons)))
        self.min_train=min_train
        self.step=step

    def run(self, features, models=None):
        if features.empty:
            raise ValueError('No hay datos para backtesting')
        missing=set(FEATURES+['categoria','mes','unidades'])-set(features.columns)
        if missing:
            raise ValueError(f'Faltan columnas: {sorted(missing)}')
        factories=Modeling().factories if models is None else models
        if not factories:
            raise ValueError('Debe existir al menos un modelo')
        records=[]
        for cat,g in features.groupby('categoria'):
            g=g.sort_values('mes').reset_index(drop=True)
            dates=pd.to_datetime(g.mes)
            if dates.duplicated().any() or not dates.dt.is_month_start.all():
                raise ValueError(f'Fechas mensuales invalidas o duplicadas: {cat}')
            expected=pd.date_range(dates.iloc[0],dates.iloc[-1],freq='MS')
            if len(expected)!=len(dates) or not (expected==dates).all():
                raise ValueError(f'Hay meses faltantes en {cat}; no se pueden construir rezagos fiables')
            max_h=max(self.horizons)
            if len(g)<self.min_train+max_h:
                raise ValueError(f'Historial insuficiente para {cat}: se requieren {self.min_train+max_h} meses con rezagos')
            for cutoff in range(self.min_train,len(g)-max_h+1,self.step):
                train=g.iloc[:cutoff]
                origin=dates.iloc[cutoff-1]
                historical=list(train.unidades.astype(float))
                for name,factory in factories.items():
                    model=factory()
                    model.fit(train[FEATURES],train.unidades)
                    recursive=historical.copy()
                    for lead in range(1,max_h+1):
                        month=origin+pd.DateOffset(months=lead)
                        row=FeatureBuilder().next_row(recursive,month)
                        estimate=max(0,float(model.predict(row[FEATURES])[0]))
                        if not np.isfinite(estimate):
                            raise ValueError(f'Prediccion no finita: {cat}, {name}')
                        recursive.append(estimate)  # NUNCA se inserta el valor real futuro.
                        for horizon in self.horizons:
                            if lead<=horizon:
                                actual=float(g.iloc[cutoff+lead-1].unidades)
                                records.append({'categoria':cat,'modelo':name,'horizonte':horizon,
                                    'origen':origin,'mes':month,'paso':lead,'real':actual,
                                    'estimado':estimate,'entrenamiento_hasta':origin})
                # Baseline: ultimo valor conocido repetido para todo el horizonte.
                for horizon in self.horizons:
                    for lead in range(1,horizon+1):
                        records.append({'categoria':cat,'modelo':'naive_last','horizonte':horizon,
                            'origen':origin,'mes':origin+pd.DateOffset(months=lead),
                            'paso':lead,'real':float(g.iloc[cutoff+lead-1].unidades),
                            'estimado':historical[-1],'entrenamiento_hasta':origin})
        pred=pd.DataFrame(records)
        summary=[]
        for (cat,name,h),group in pred.groupby(['categoria','modelo','horizonte']):
            summary.append({'categoria':cat,'modelo':name,'horizonte':h,
                'origenes':group.origen.nunique(),'observaciones':len(group),
                **Evaluation().metrics(group.real,group.estimado)})
        by_step=[]
        for (cat,name,h,step),group in pred.groupby(['categoria','modelo','horizonte','paso']):
            by_step.append({'categoria':cat,'modelo':name,'horizonte':h,'paso':step,
                            **Evaluation().metrics(group.real,group.estimado)})
        return pred,pd.DataFrame(summary),pd.DataFrame(by_step)

    def export(self, features, output='output', models=None):
        pred,summary,steps=self.run(features,models)
        path=Path(output);path.mkdir(parents=True,exist_ok=True)
        pred.to_csv(path/'backtest_recursivo_predicciones.csv',index=False)
        summary.to_csv(path/'backtest_recursivo_metricas.csv',index=False)
        steps.to_csv(path/'backtest_recursivo_por_paso.csv',index=False)
        return pred,summary,steps
