import numpy as np
import pandas as pd
FEATURES=['lag1','lag2','lag3','promedio3','sin_mes','cos_mes','tendencia']
class FeatureBuilder:
    def build(self,df):
        if df.empty:raise ValueError('No hay registros limpios para generar caracteristicas')
        x=df.assign(mes=df.fecha.dt.to_period('M').dt.to_timestamp()).groupby(['categoria','mes'],as_index=False).unidades.sum()
        parts=[]
        for cat,g in x.groupby('categoria'):
            g=g.sort_values('mes').copy()
            for i in range(1,4):g[f'lag{i}']=g.unidades.shift(i)
            g['promedio3']=g.unidades.shift().rolling(3).mean()
            g['sin_mes']=np.sin(2*np.pi*g.mes.dt.month/12)
            g['cos_mes']=np.cos(2*np.pi*g.mes.dt.month/12)
            g['tendencia']=g.mes.dt.year*12+g.mes.dt.month
            parts.append(g)
        result=pd.concat(parts).dropna().reset_index(drop=True)
        if result.empty:raise ValueError('Historial insuficiente para generar rezagos de tres meses')
        return result
    def next_row(self,history,month):
        if len(history)<3:raise ValueError("Se necesitan al menos 3 observaciones")
        v=history[-3:]
        return pd.DataFrame([{'lag1':v[-1],'lag2':v[-2],'lag3':v[-3],'promedio3':np.mean(v),'sin_mes':np.sin(2*np.pi*month.month/12),'cos_mes':np.cos(2*np.pi*month.month/12),'tendencia':month.year*12+month.month}])
