# Reporte final de pronostico por categoria

## Calidad de datos
{'filas': 6136, 'duplicados': 292, 'faltantes': {'fecha': 0, 'categoria': 307, 'unidades': 310}, 'fechas_invalidas': 0, 'categorias_invalidas': 307, 'unidades_no_numericas_o_faltantes': 310, 'unidades_negativas': 0, 'unidades_infinitas': 0}

## Comparacion de modelos
| categoria        | modelo        |   MAE |   RMSE |    R2 |   WAPE |
|:-----------------|:--------------|------:|-------:|------:|-------:|
| Abarrotes        | ridge         | 81.58 |  95.2  |  0.21 |  12.84 |
| Abarrotes        | random_forest | 90.46 | 105.37 |  0.03 |  14.23 |
| Bebidas          | ridge         | 81.71 | 104.34 |  0.23 |  17.84 |
| Bebidas          | random_forest | 86.26 | 110.39 |  0.14 |  18.84 |
| Cuidado Personal | ridge         | 63.04 |  75.73 | -0.2  |  20.89 |
| Cuidado Personal | random_forest | 51.75 |  63.1  |  0.17 |  17.15 |
| Limpieza         | ridge         | 28.18 |  37.45 | -0.14 |   8.29 |
| Limpieza         | random_forest | 30.44 |  40.09 | -0.31 |   8.95 |

## Interpretacion
MAE mide el error promedio en unidades; RMSE penaliza errores grandes; R2 mide ajuste respecto a la media y WAPE el error porcentual agregado.

## Limitaciones
Datos de ejemplo sinteticos; seleccion sobre prueba temporal con posible optimismo; pronostico recursivo puede acumular error; ventas observadas no equivalen a demanda si hubo agotados.

## Recomendaciones
Incorporar ventas reales, validacion temporal adicional, inventario y nivel sucursal-categoria. Medir reduccion de faltantes y exceso de inventario antes del despliegue.