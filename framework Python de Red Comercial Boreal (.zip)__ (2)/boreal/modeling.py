from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .Featurebuilder import FEATURES,FeatureBuilder
from .evaluation import Evaluation
import pandas as pd
import numpy as np
class Modeling:
    def __init__(self):
        self.factories={'ridge':lambda:make_pipeline(StandardScaler(),Ridge(alpha=10)), 'random_forest':lambda:RandomForestRegressor(n_estimators=100,random_state=42,min_samples_leaf=2)}
    def run(self,df,horizon=3,test_months=6):
        if horizon<1 or test_months<2:raise ValueError("Horizonte o periodo de prueba invalido")
        if df.empty:raise ValueError("No hay datos para entrenar")
        metrics=[];forecasts=[];actuals=[]
        for cat,g in df.groupby('categoria'):
            g=g.sort_values('mes').reset_index(drop=True)
            if len(g)<test_months+12:raise ValueError(f'Historial insuficiente: {cat}')
            tr,te=g.iloc[:-test_months],g.iloc[-test_months:]
            trained=[]
            for name,factory in self.factories.items():
                m=factory();m.fit(tr[FEATURES],tr.unidades)
                pred=np.maximum(0,m.predict(te[FEATURES]));score=Evaluation().metrics(te.unidades,pred)
                metrics.append({'categoria':cat,'modelo':name,**score});trained.append((score['MAE'],name,factory))
                actuals.extend([{'categoria':cat,'mes':str(row.mes.date()),'modelo':name,'real':row.unidades,'estimado':float(v)} for (_,row),v in zip(te.iterrows(),pred)])
            _,name,factory=min(trained,key=lambda t:t[0]);model=factory();model.fit(g[FEATURES],g.unidades)
            history=list(g.unidades);month=g.mes.max()
            for step in range(1,horizon+1):
                month=month+pd.DateOffset(months=1)
                y=max(0,float(model.predict(FeatureBuilder().next_row(history,month)[FEATURES])[0]));history.append(y)
                forecasts.append({'categoria':cat,'mes':str(month.date()),'unidades_pronosticadas':round(y,2),'modelo':name})
        return pd.DataFrame(metrics),pd.DataFrame(forecasts),pd.DataFrame(actuals)
