# Evaluación

Página generada por `uv run churn reproduce`; no se edita a mano.

El modelo que se sirve es **tabla de puntos**: AUC-ROC 0,941 [0,939 a 0,942]. Se midió sobre 125.000 clientes, cada uno puntuado por un modelo que no lo vio. Los corchetes son el intervalo del 95 % (bootstrap por cliente).

**Los datos son simulados.** Estas cifras dicen lo bien que se recupera la regla con la que se generaron, no lo que pasaría con clientes reales (ver [la ficha](ficha-del-modelo.md)).

## Comparación

![AUC de cada modelo](img/comparacion.svg)

| Modelo | AUC-ROC | Frente al mejor | Pérdida log. | Acierto | Precisión | Cobertura | F1 | Peso |
|---|---|---|---|---|---|---|---|---|
| Clase mayoritaria | 0,5000 [0,4978 a 0,5022] | −0,4419 | 0,693 | 51,3 % | 51,3 % | 100,0 % | 0,678 | 1 KB |
| Regla de 3 alarmas | 0,7933 [0,7908 a 0,7957] | −0,1486 | 0,518 | 74,9 % | 71,9 % | 83,9 % | 0,774 | 0 KB |
| **Tabla de puntos** | 0,9406 [0,9394 a 0,9417] | −0,0013 | 0,299 | 84,7 % | 83,6 % | 87,2 % | 0,854 | 1 KB |
| Regresión logística | 0,8915 [0,8898 a 0,8932] | −0,0504 | 0,412 | 80,2 % | 80,8 % | 80,7 % | 0,807 | 4 KB |
| Random Forest | 0,9365 [0,9351 a 0,9377] | −0,0054 | 0,338 | 84,6 % | 84,2 % | 86,2 % | 0,852 | 184.165 KB |
| XGBoost | 0,9419 [0,9407 a 0,9430] | 0,0000 | 0,295 | 84,7 % | 85,7 % | 84,3 % | 0,850 | 1.157 KB |

Se elige el modelo más simple que quede a menos de 0,002 de AUC del mejor; ese margen es una decisión, no un resultado. El mejor es XGBoost; diferencia del elegido, −0,0013 [−0,0018 a −0,0008]. Acierto, precisión, cobertura y F1 usan el umbral 0,5. El peso es el del modelo guardado.

## Calibración

¿Se va el 30 % de los clientes a los que el modelo les da un 30 %? La distancia media entre lo dicho y lo ocurrido es de 1,4 puntos.

![Calibración](img/calibracion.svg)

| Riesgo que dice | Se fueron | Clientes |
|---|---|---|
| 0,5 % | 0,0 % | 12.500 |
| 2,7 % | 1,8 % | 12.500 |
| 9,1 % | 10,0 % | 12.500 |
| 18,7 % | 21,7 % | 12.500 |
| 48,0 % | 50,2 % | 12.500 |
| 56,8 % | 54,1 % | 12.500 |
| 86,6 % | 84,6 % | 12.500 |
| 92,6 % | 91,6 % | 12.500 |
| 98,7 % | 99,4 % | 12.500 |
| 99,8 % | 100,0 % | 12.500 |

## Cuánto se gana

Ejemplo con una llamada que cuesta 5, un cliente que vale 60 y 20 % de éxito al llamar. Compensa llamar desde un riesgo del 41,7 %.

| A quién se llama | Ganancia por cada 1.000 clientes |
|---|---|
| A todos | 1.161 |
| Clase mayoritaria | 1.161 [1.127 a 1.196] |
| Regla de 3 alarmas | 2.174 [2.148 a 2.200] |
| Tabla de puntos | 2.759 [2.734 a 2.785] |
| Regresión logística | 2.442 [2.417 a 2.466] |
| Random Forest | 2.732 [2.707 a 2.758] |
| XGBoost | 2.767 [2.743 a 2.792] |

Las tres cifras del negocio son supuestos de ejemplo. El éxito se supone igual para todos, y eso solo lo confirma un experimento con un grupo al que no se llame.

## Si tu tasa de abandono es otra

En estos datos se va el 51,3 %; en un negocio real se va mucha menos gente. Si no se le dice al modelo la tasa real (`--churn-rate`), avisa de más, y la campaña gana menos o pierde dinero.

| Se va | Se llama a | De ellos, se iban | Ganancia por 1.000, corrigiendo | Sin corregir |
|---|---|---|---|---|
| 20 % | 19,2 % | 77,3 % | 820 | 326 |
| 5 % | 2,3 % | 94,7 % | 145 | −838 |

## Dónde falla

Con el umbral 0,5. «Se le escapan» es la parte de los que se fueron y no avisó; «falsas alarmas», la parte de los que se quedaron y avisó.

| Variable | Grupo | Clientes | Se van | Dice el modelo | AUC | Se le escapan | Falsas alarmas |
|---|---|---|---|---|---|---|---|
| Plan | Family | 31.072 | 34,6 % | 34,4 % | 0,930 | 21,4 % | 12,4 % |
| Plan | Free | 31.269 | 79,4 % | 79,4 % | 0,933 | 5,2 % | 41,3 % |
| Plan | Premium | 31.354 | 33,9 % | 34,1 % | 0,929 | 22,0 % | 12,5 % |
| Plan | Student | 31.305 | 57,4 % | 57,4 % | 0,923 | 12,6 % | 24,0 % |
| Consultas a soporte | High | 41.583 | 74,3 % | 74,3 % | 0,926 | 6,9 % | 37,2 % |
| Consultas a soporte | Low | 41.873 | 28,9 % | 28,9 % | 0,938 | 24,1 % | 9,9 % |
| Consultas a soporte | Medium | 41.544 | 50,9 % | 50,9 % | 0,925 | 14,9 % | 19,8 % |
| Horas a la semana | hasta 5 | 12.447 | 89,1 % | 89,1 % | 0,944 | 2,6 % | 54,7 % |
| Horas a la semana | de 5 a 10 | 12.536 | 72,5 % | 72,5 % | 0,926 | 7,5 % | 35,4 % |
| Horas a la semana | de 10 a 40 | 75.007 | 49,6 % | 49,6 % | 0,927 | 14,9 % | 19,4 % |
| Horas a la semana | más de 40 | 25.010 | 27,3 % | 27,3 % | 0,939 | 24,5 % | 9,2 % |
| Edad | hasta 24 | 14.153 | 62,1 % | 62,1 % | 0,933 | 10,4 % | 24,5 % |
| Edad | de 25 a 34 | 20.413 | 50,8 % | 50,9 % | 0,934 | 13,4 % | 15,0 % |
| Edad | de 35 a 60 | 52.259 | 40,6 % | 40,6 % | 0,936 | 16,9 % | 14,4 % |
| Edad | 61 o más | 38.175 | 62,3 % | 62,3 % | 0,934 | 9,7 % | 25,5 % |
| Años de alta | hasta 1 | 15.676 | 51,3 % | 51,4 % | 0,940 | 12,7 % | 18,2 % |
| Años de alta | de 1 a 3 | 31.188 | 51,2 % | 51,2 % | 0,941 | 12,6 % | 18,1 % |
| Años de alta | más de 3 | 78.136 | 51,4 % | 51,4 % | 0,940 | 12,8 % | 18,0 % |
