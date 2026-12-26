# Streaming Churn

¿Qué clientes de un servicio de música están por cancelar, por qué, y a cuáles compensa llamar? Este proyecto lo responde con un modelo que cabe en una tabla de 22 números, y una demo donde pones tus costes y sale la lista de llamadas.

![La demo: llama a 579 de 1.000 clientes y ganas $2.646](docs/img/demo.png)

## Probarlo

Necesitas [uv](https://docs.astral.sh/uv/) (instala Python si hace falta). El modelo ya viene entrenado.

```bash
git clone https://github.com/jbeleno/streaming-churn-prediction-model.git
cd streaming-churn-prediction-model
uv run churn demo
```

## Qué tan bueno es

| Modelo | AUC-ROC | Acierto | Ganancia por 1.000 clientes* |
|---|---|---|---|
| Decir siempre lo mismo | 0,500 | 51,3 % | 1.161 |
| Contar tres señales a mano | 0,793 | 74,9 % | 2.174 |
| **Tabla de puntos (la que se usa)** | **0,941** | **84,7 %** | **2.759** |
| XGBoost | 0,942 | 84,7 % | 2.767 |

\* Con una llamada de $5, un cliente de $60 y un 20 % de éxito al llamar.

Este es el modelo entero:

![Puntos que suma o resta cada respuesta](docs/img/tabla-de-puntos.svg)

Tres cosas que hay que saber antes de fiarse:

1. **Los datos son simulados.** Las variables no guardan relación entre sí y el abandono cambia de golpe en números redondos (5, 10 y 40 horas a la semana). El 0,941 es real, pero mide lo bien que se encuentra la regla de un simulador, no lo que pasaría con clientes de verdad. Las pruebas están en [la ficha del modelo](docs/ficha-del-modelo.md).
2. **XGBoost gana por una milésima** y la diferencia no es azar. Se usa la tabla porque esa milésima son $8 por cada 1.000 clientes, y a cambio cada decisión se puede leer.
3. **El modelo dice quién se va, no a quién convence una llamada.** Eso solo lo dice un experimento.

Cada cifra sale de puntuar a 125.000 clientes con modelos que no los vieron (validación cruzada anidada). Con sus intervalos, la calibración y los fallos por grupo, en [la evaluación](docs/evaluacion.md).

## Usarlo desde la terminal

```bash
# A quién llamar: escribe calls.csv, de más a menos ganancia esperada y con sus motivos
uv run churn plan --input data/test.csv --cost 5 --value 60 --success 0.2

# Si en tu negocio se va el 5 % y no la mitad, díselo: cambia el riesgo de todos
uv run churn plan --input data/test.csv --churn-rate 0.05

# Por qué un cliente tiene ese riesgo
uv run churn explain --input data/test.csv --customer 200001
```

El CSV necesita las ocho columnas de la tabla: `weekly_hours`, `subscription_type`, `customer_service_inquiries`, `age`, `song_skip_rate`, `num_subscription_pauses`, `notifications_clicked` y `weekly_unique_songs`. Las demás se ignoran. Va en UTF-8, con comas o como lo guarda una hoja de cálculo en español (`;` y coma decimal). Si falta algo o hay valores imposibles, dice todo lo que está mal de una vez.

Desde Python:

```python
import pandas as pd

from churn.dataset import SCORECARD_JSON
from churn.scorecard import Scorecard

scorecard = Scorecard.load(SCORECARD_JSON)
risk = scorecard.probability(pd.read_csv("data/test.csv"))
```

## Repetir el experimento

```bash
uv run churn reproduce                # entrena, compara, elige y escribe models/ y docs/
uv run churn reproduce --sample 4000  # con 4.000 clientes y en prueba/, para probar
```

El completo tarda unos 4 minutos en un Mac ARM de 10 núcleos y vuelve a escribir los mismos ficheros. Casi todo el tiempo es de Random Forest y XGBoost; la tabla de puntos se entrena en 2 segundos. En macOS, XGBoost necesita `brew install libomp`; la demo no.

Para entrenar con tus datos: `--train-csv clientes.csv`, con las columnas de `data/train.csv`.

## Por dentro

[Arquitectura](docs/arquitectura.md) · [Ficha del modelo](docs/ficha-del-modelo.md) · [Evaluación](docs/evaluacion.md)

Antes de publicar un cambio, un solo comando pasa estilo, tipos, pruebas y cobertura en Python 3.12 y 3.14:

```bash
./check.sh
```

`notebooks/analisis_exploratorio.ipynb` es el cuaderno con el que empezó el proyecto, con sus salidas originales. Sus cifras (AUC 0,9347 con Random Forest) no son las de aquí: usa otra codificación, y su búsqueda de ajustes puntuaba `nan` en todos los candidatos, así que no llegó a elegir ninguno. El código está corregido; las salidas, no regeneradas. Se abre con `uv run --group notebook jupyter lab notebooks`.

## Licencia

[MIT](LICENSE) para el código. Los datos son de Michael ODonnell, que los publicó para una [competición de Kaggle](https://www.kaggle.com/competitions/streaming-subscription-churn-model/data), también con licencia MIT.

## Autor

**Jesús Beleño** — [LinkedIn](https://www.linkedin.com/in/jesus-beleno/) · [@jbeleno](https://github.com/jbeleno)
