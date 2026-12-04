# Reporte final de pronostico por categoria

## Calidad de datos
{'filas': 211, 'duplicados': 19, 'faltantes': {'fecha': 0, 'categoria': 0, 'unidades': 105}, 'fechas_invalidas': 0, 'categorias_invalidas': 0, 'unidades_no_numericas_o_faltantes': 105, 'unidades_negativas': 0, 'unidades_infinitas': 0}

## Comparacion de modelos
| categoria        | modelo        |    MAE |   RMSE |         R2 |   WAPE |
|:-----------------|:--------------|-------:|-------:|-----------:|-------:|
| Abarrotes        | ridge         | 524.45 | 665.06 |       0.16 |  56.26 |
| Abarrotes        | random_forest | 889.44 | 898.07 |      -0.53 |  95.42 |
| Bebidas          | ridge         | 396.55 | 400.89 | -128571    |  92.54 |
| Bebidas          | random_forest | 596.09 | 615.38 | -302956    | 139.11 |
| Cuidado Personal | ridge         | 253.83 | 311.05 |     -97.89 | 102.59 |
| Cuidado Personal | random_forest | 284.75 | 301.88 |     -92.15 | 115.09 |
| Limpieza         | ridge         | 352.91 | 616.49 |      -0.04 |  57.78 |
| Limpieza         | random_forest | 413.19 | 685.43 |      -0.28 |  67.64 |

## Interpretacion
MAE mide el error promedio en unidades; RMSE penaliza errores grandes; R2 mide ajuste respecto a la media y WAPE el error porcentual agregado.

## Limitaciones
Datos de ejemplo sinteticos; seleccion sobre prueba temporal con posible optimismo; pronostico recursivo puede acumular error; ventas observadas no equivalen a demanda si hubo agotados.

## Recomendaciones
Incorporar ventas reales, validacion temporal adicional, inventario y nivel sucursal-categoria. Medir reduccion de faltantes y exceso de inventario antes del despliegue.