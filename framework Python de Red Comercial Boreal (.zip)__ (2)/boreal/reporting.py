from pathlib import Path
from .visualization import Visualization
class Reporting:
    def save(self,history,metrics,forecast,actuals,quality,output):
        out=Path(output);out.mkdir(parents=True,exist_ok=True)
        for name,data in [('historico',history),('metricas',metrics),('pronostico',forecast),('comparacion_real_predicho',actuals)]:data.to_csv(out/f'{name}.csv',index=False)
        Visualization().plot(history,metrics,out)
        text=['# Reporte final de pronostico por categoria','','## Calidad de datos',str(quality),'','## Comparacion de modelos',metrics.round(2).to_markdown(index=False),'','## Interpretacion','MAE mide el error promedio en unidades; RMSE penaliza errores grandes; R2 mide ajuste respecto a la media y WAPE el error porcentual agregado.','','## Limitaciones','Datos de ejemplo sinteticos; seleccion sobre prueba temporal con posible optimismo; pronostico recursivo puede acumular error; ventas observadas no equivalen a demanda si hubo agotados.','','## Recomendaciones','Incorporar ventas reales, validacion temporal adicional, inventario y nivel sucursal-categoria. Medir reduccion de faltantes y exceso de inventario antes del despliegue.']
        (out/'reporte_final.md').write_text('\n'.join(text),encoding='utf-8')
