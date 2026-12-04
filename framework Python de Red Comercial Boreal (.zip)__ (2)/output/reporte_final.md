# Reporte final de pronostico por categoria

## Calidad de datos
{'filas': 192, 'duplicados': 0, 'faltantes': {'fecha': 0, 'categoria': 0, 'unidades': 0}, 'fechas_invalidas': 0, 'categorias_invalidas': 0, 'unidades_no_numericas_o_faltantes': 0, 'unidades_negativas': 0, 'unidades_infinitas': 0}

## Comparacion de modelos
| categoria        | modelo        |   MAE |   RMSE |   R2 |   WAPE |
|:-----------------|:--------------|------:|-------:|-----:|-------:|
| Abarrotes        | ridge         | 36.99 |  46.98 | 0.44 |   6.56 |
| Abarrotes        | random_forest | 30.66 |  38.37 | 0.63 |   5.44 |
| Bebidas          | ridge         | 30.83 |  34.53 | 0.35 |   8.24 |
| Bebidas          | random_forest | 14.84 |  22.51 | 0.73 |   3.97 |
| Cuidado Personal | ridge         | 17.26 |  20.97 | 0.56 |   6.95 |
| Cuidado Personal | random_forest | 19.04 |  21.57 | 0.53 |   7.67 |
| Limpieza         | ridge         | 50.79 |  55.01 | 0.22 |  15.56 |
| Limpieza         | random_forest | 49.63 |  57.85 | 0.14 |  15.21 |

## Interpretacion
MAE mide el error promedio en unidades; RMSE penaliza errores grandes; R2 mide ajuste respecto a la media y WAPE el error porcentual agregado.

## Limitaciones
Datos de ejemplo sinteticos; seleccion sobre prueba temporal con posible optimismo; pronostico recursivo puede acumular error; ventas observadas no equivalen a demanda si hubo agotados.

## Recomendaciones
Incorporar ventas reales, validacion temporal adicional, inventario y nivel sucursal-categoria. Medir reduccion de faltantes y exceso de inventario antes del despliegue.