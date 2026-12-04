import numpy as np
import pandas as pd
REQUIRED=['fecha','categoria','unidades']
class Quality:
    def check(self,df):
        if not isinstance(df,pd.DataFrame):raise TypeError('Se requiere un DataFrame')
        missing=sorted(set(REQUIRED)-set(df.columns))
        if missing:raise ValueError(f'Faltan columnas: {missing}')
        if df.empty:raise ValueError('El conjunto de datos esta vacio')
        dates=pd.to_datetime(df.fecha,errors='coerce')
        values=pd.to_numeric(df.unidades,errors='coerce')
        invalid_categories=df.categoria.isna() | df.categoria.astype('string').str.strip().eq('').fillna(True)
        return {'filas':len(df),'duplicados':int(df.duplicated().sum()),
          'faltantes':df.isna().sum().to_dict(), 'fechas_invalidas':int(dates.isna().sum()),
          'categorias_invalidas':int(invalid_categories.sum()),
          'unidades_no_numericas_o_faltantes':int(values.isna().sum()),
          'unidades_negativas':int((values<0).sum()),
          'unidades_infinitas':int(np.isinf(values).sum())}
