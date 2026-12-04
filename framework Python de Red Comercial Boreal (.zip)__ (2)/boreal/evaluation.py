import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
class Evaluation:
    def metrics(self,y,p):
        if len(y)==0 or len(y)!=len(p):raise ValueError("Series vacias o de diferente longitud")
        if not np.isfinite(np.asarray(y,dtype=float)).all() or not np.isfinite(np.asarray(p,dtype=float)).all():raise ValueError("Metricas requieren valores finitos")
        return {'MAE':mean_absolute_error(y,p),'RMSE':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p),'WAPE':100*np.sum(np.abs(np.asarray(y)-np.asarray(p)))/max(np.sum(np.abs(y)),1e-9)}
