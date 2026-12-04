# Arquitectura modular

Modulos: `cleaning`, `config`, `data_loader`, `evaluation`, `Featurebuilder`, `modeling`, `pipeline`, `quality`, `reporting`, `visualization`.

Ejecutar: `pip install -r requirements.txt` y `python main.py`.

Datos reales: `python main.py --input ruta/ventas.csv --horizon 3`.

Columnas obligatorias: `fecha`, `categoria`, `unidades`. Fuentes: CSV, XLSX, Parquet, SQLite (tabla `ventas`).

Sin entrada, genera datos sinteticos para demostracion. Resultados en `output/`. Modelos Ridge y Random Forest; metricas MAE, RMSE, R2 y WAPE. Los resultados no estan validados para produccion.

## Validaciones y pruebas

Se verifica esquema obligatorio, archivos existentes, formatos soportados, datos vacios, fechas invalidas, categorias vacias, duplicados, unidades negativas/no numericas/infinitas, imputacion, historial suficiente, configuracion de horizonte y prueba, y series validas para metricas.

Ejecutar las pruebas unitarias y de integracion:

```bash
python -m pytest -v
```

Las pruebas cubren los modulos de carga, calidad, limpieza, caracteristicas, modelado, evaluacion, configuracion y flujo completo. La auditoria se devuelve desde `Quality.check`; los valores atipicos se marcan, no se eliminan automaticamente. La seleccion de modelo en prueba es exploratoria; para produccion usar validacion temporal separada.

## Pruebas de regresion con historicos

`src/backtesting.py` implementa evaluacion de **origen movil expansivo**, con reentrenamiento en cada corte, sin entrenar con el mes objetivo. Usa rezagos historicos reales para pronosticos de **un mes adelante**. Compara Ridge y Random Forest contra `naive_lag1` y produce MAE, RMSE, R2 y WAPE por categoria. `tests/test_historical_regression.py` verifica separacion temporal, baseline, estabilidad de predicciones pasadas ante cambios futuros, limites de degradacion y metricas finitas.

Ejemplo de uso:

```python
from src.data_loader import DataLoader
from src.cleaning import Cleaning
from src.Featurebuilder import FeatureBuilder
from src.backtesting import HistoricalBacktester

raw = DataLoader().load('data/ventas_demo.csv')
features = FeatureBuilder().build(Cleaning().run(raw))
predicciones, metricas = HistoricalBacktester(min_train=18, step=1).run(features)
predicciones.to_csv('output/backtest_predicciones.csv', index=False)
metricas.to_csv('output/backtest_metricas.csv', index=False)
```

**Nota:** las pruebas incluidas usan una serie historica sintetica y umbrales demostrativos. Con datos reales, congelar una muestra historica versionada y definir umbrales MAE/WAPE por categoria antes de aprobar cambios. Para un pronostico multi-mes sin ventas intermedias observadas, usar evaluacion recursiva por horizonte; el backtesting incluido es de un paso. Los meses ausentes deben auditarse antes de construir los rezagos.

## Backtesting recursivo para horizontes de 3 y 6 meses

`src/recursive_backtesting.py` implementa `RecursiveBacktester` con origen movil y ventana de entrenamiento expansiva. En cada corte, entrena exclusivamente con el pasado y genera 6 pasos recursivos: el siguiente rezago usa la **prediccion previa**, nunca la venta real futura. Calcula MAE, RMSE, R2 y WAPE por categoria, modelo, horizonte y paso. Compara contra `naive_last` (ultima venta observada repetida).

```python
from src.data_loader import DataLoader
from src.cleaning import Cleaning
from src.Featurebuilder import FeatureBuilder
from src.recursive_backtesting import RecursiveBacktester

features = FeatureBuilder().build(Cleaning().run(DataLoader().load('data/ventas_demo.csv')))
predicciones, metricas, por_paso = RecursiveBacktester(
    horizons=(3, 6), min_train=18, step=3
).export(features, 'output')
```

Salidas: `backtest_recursivo_predicciones.csv`, `backtest_recursivo_metricas.csv`, `backtest_recursivo_por_paso.csv`.

**Condiciones:** al menos `min_train + max(horizons)` meses con rezagos por categoria, sin huecos mensuales. Los datos demo son sinteticos. Las metricas agregadas incluyen meses repetidos entre origenes; para validacion final reservar un periodo no utilizado en seleccion. Las pruebas no sustituyen una evaluacion economica del inventario.

## Integracion automatica en pipeline.py

`Pipeline.run()` ejecuta automaticamente el backtesting recursivo para horizontes 3 y 6 meses, despues de generar el pronostico habitual. Se exportan las tres tablas recursivas al mismo directorio de salida. Configuracion mediante `Config(recursive_horizons=(3,6), recursive_min_train=18, recursive_step=3, enable_recursive_backtest=True)`. Desactivar con `--skip-recursive-backtest`. Ajustar frecuencia con `--recursive-step 6`.

```bash
python main.py --recursive-step 3
python main.py --skip-recursive-backtest
python -m pytest -q
```

## Generador de datos sinteticos

El modulo `generate_sample_data.py` produce registros diarios reproducibles para cuatro categorias, con tendencia, estacionalidad, pico de diciembre y ruido configurable. `months` conserva la duracion del periodo y el volumen mensual base se distribuye entre sus dias; el pipeline agrega las ventas por mes para el pronostico. **Son datos dummy, no ventas reales**. Incluye inyeccion opcional de faltantes, duplicados, valores atipicos, categorias invalidas (nulas o vacias) y fechas invalidas (nulas o no parseables). Activar estas ultimas con `--invalid-date-rate` (por defecto, 0%).

```bash
python generate_sample_data.py --output data/ventas_demo.csv --months 48 --seed 42
python generate_sample_data.py --output data/ventas_calidad.csv --months 48 --missing-rate 0.03 --duplicate-rate 0.02 --outlier-rate 0.01 --invalid-category-rate 0.05 --invalid-date-rate 0.05
python main.py --input data/ventas_demo.csv
python -m pytest -q
```

Tambien admite XLSX y Parquet. `python main.py` genera automaticamente un CSV de ejemplo si no se especifica `--input`. Para backtesting de 6 meses se recomiendan 36 o mas meses; el minimo del generador es 27, pero los parametros de entrenamiento pueden exigir mas. La inyeccion de faltantes puede alterar la serie; usar tasas moderadas y revisar la auditoria de calidad.
