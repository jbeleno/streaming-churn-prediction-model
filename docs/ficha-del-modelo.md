# Ficha del modelo

## Qué es

Una tabla de puntos que estima el riesgo de que un cliente de un servicio de música cancele. Está entera en [`models/scorecard.json`](../models/scorecard.json) y dibujada en [`img/tabla-de-puntos.svg`](img/tabla-de-puntos.svg).

## Datos

- **Origen:** competición de Kaggle [Streaming Subscription Churn Model](https://www.kaggle.com/competitions/streaming-subscription-churn-model). `train.csv` tiene 125.000 clientes con su desenlace; `test.csv`, 75.000 sin él.
- **Huella:** el SHA-256 de cada fichero está en [`dataset.py`](../src/churn/dataset.py). `churn reproduce` avisa si no coincide.
- **Condiciones de uso:** licencia MIT, según la [pestaña de datos](https://www.kaggle.com/competitions/streaming-subscription-churn-model/data) de la competición, que organizó Michael ODonnell. Sus reglas no limitan compartirlos.
- **Sin filas repetidas** dentro de `train.csv`, ni compartidas entre los dos ficheros.

### Son simulados

La página pública no lo dice, pero los datos lo delatan:

- Las 13 variables numéricas se reparten por igual en todo su rango y no guardan relación entre sí (la mayor correlación de Spearman es 0,007). Entre personas reales, quien escucha más horas pone más canciones.
- Hay cosas imposibles: en el 29,6 % de las filas se escuchan más canciones distintas que canciones, y en el 24,6 % se comparten más listas de las creadas.
- La descripción no cuadra con los datos: dice que las pausas llegan a 2 y que la sesión media va en horas, y aquí las pausas llegan a 4 y la sesión, a 120.
- El abandono cambia de golpe en números redondos: 89 % por debajo de 5 horas semanales, 73 % entre 5 y 10, 50 % entre 10 y 40, y 27 % por encima de 40.

Es decir, alguien escribió una regla con umbrales y le añadió azar. Un AUC alto aquí significa «el modelo encontró la regla».

## Para qué sirve

- Aprender o enseñar cómo se pasa de una probabilidad a una decisión con dinero de por medio.
- Punto de partida para entrenar con datos propios: mismas columnas, `churn reproduce --train-csv`.

## Para qué no

- **Llamar a clientes reales con los pesos publicados.** No salen de clientes reales.
- **Saber por qué se va alguien.** Los motivos dicen qué acompaña a la gente que se va, no qué la hace irse.
- **Saber a quién convence una llamada.** El cálculo supone el mismo éxito con todos. Los experimentos de [Ascarza (2018)](https://doi.org/10.1509/jmr.16.0163) encontraron que los clientes de más riesgo no son por fuerza los que más responden. Hace falta un grupo al azar al que no se llame.
- **Decidir algo que perjudique a una persona.** La edad entra en la cuenta.

## Riesgos que estos datos no dejan comprobar

- **Cuándo se midió cada cosa.** No hay fechas. Si las horas o las consultas a soporte se anotaron después de cancelar, en la vida real no estarían disponibles a tiempo y el modelo acertaría menos.
- **Si aguanta el paso del tiempo.** Sin fechas no se puede entrenar con un mes y probar con el siguiente.

## Cifras

En [la evaluación](evaluacion.md): comparación con intervalos, calibración, ganancia, otras tasas de abandono y fallos por grupo.
