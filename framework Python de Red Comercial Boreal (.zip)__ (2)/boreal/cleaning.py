import numpy as np
import pandas as pd
class Cleaning:
    def run(self,df):
        df=df.copy().drop_duplicates()
        df['fecha']=pd.to_datetime(df.fecha,errors='coerce')
        df['categoria']=df.categoria.astype('string').str.strip().str.title()
        df['unidades']=pd.to_numeric(df.unidades,errors='coerce')
        df=df.dropna(subset=['fecha','categoria'])
        df=df[df.categoria.ne('')].copy()
        df.loc[~np.isfinite(df.unidades) | (df.unidades<0),'unidades']=np.nan
        df['atipico']=False
        for cat,g in df.groupby('categoria'):
            q1,q3=g.unidades.quantile([.25,.75]);iqr=q3-q1
            if pd.notna(iqr):
                df.loc[g.index,'atipico']=(g.unidades.gt(q3+3*iqr)|g.unidades.lt(max(0,q1-3*iqr))).fillna(False)
        df['unidades']=df.unidades.fillna(df.groupby('categoria').unidades.transform('median'))
        return df.dropna(subset=['unidades'])
