# Streaming Churn Prediction

[![CI](https://github.com/jbeleno/streaming-churn-prediction-model/actions/workflows/ci.yml/badge.svg)](https://github.com/jbeleno/streaming-churn-prediction-model/actions/workflows/ci.yml)

Clasificador que predice el **abandono de suscripción** en un servicio de streaming, entrenado con 125.000 usuarios y 18 variables. Compara Random Forest, XGBoost y regresión logística; el mejor, XGBoost, logra **AUC-ROC 0,9415** y **F1 0,850** en validación.

> Submission para la [competición de Kaggle "Streaming Subscription Churn Model"](https://www.kaggle.com/competitions/streaming-subscription-churn-model/team).

## Resultados

| Modelo | AUC-ROC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost** | **0,9415** | **0,8477** | **0,8583** | **0,8424** | **0,8503** |
| Random Forest | 0,9379 | 0,8482 | 0,8443 | 0,8637 | 0,8539 |
| Regresión logística | 0,8934 | 0,8046 | 0,8098 | 0,8094 | 0,8096 |

Cómo se mide: de las 125.000 filas de `train.csv` se aparta un 20 % (25.000, estratificado, `random_state=42`) que no interviene en el entrenamiento. Los hiperparámetros se eligen por AUC-ROC con validación cruzada estratificada de 5 particiones sobre el 80 % restante. Accuracy, precision, recall y F1 usan el umbral 0,5. `test.csv` no tiene etiquetas, así que no produce métricas. Las cifras pueden variar en los últimos decimales según la plataforma y las versiones de las librerías (las usadas están en `uv.lock`).

### Lo que dicen los datos

- **Plan**: abandona el 79,4 % en Free, el 57,4 % en Student y el 34-35 % en Premium y Family.
- **Consultas a soporte**: 28,9 % de abandono con pocas, 50,9 % con un nivel medio y 74,3 % con muchas.
- **Pausas**: con 3 o 4 pausas previas abandona cerca del 65 %; con 2 o menos, el 42-43 %.
- **Uso**: quien abandona escucha 20,8 horas semanales de media; quien se queda, 29,5.

Variables con más peso en el Random Forest: horas semanales, consultas a soporte, tipo de suscripción, tasa de salto, edad y pausas.

## Instalación

Requisitos: [uv](https://docs.astral.sh/uv/) (instala Python si no lo tienes; 3.12 o superior). En macOS, XGBoost necesita OpenMP: `brew install libomp`.

```bash
git clone https://github.com/jbeleno/streaming-churn-prediction-model.git
cd streaming-churn-prediction-model
uv sync
uv run pytest
```

## Entrenar

```bash
uv run python -m src.train --quick --n-iter 3     # prueba con 5.000 filas, menos de 1 minuto
uv run python -m src.train --n-jobs 2             # completo, unos 30 minutos con 2 procesos (medido en un Mac ARM de 10 núcleos); casi todo es Random Forest, y su modelo ocupa unos 900 MB
```

Deja en `artifacts/` un `<modelo>.joblib` por modelo (preprocesado incluido) y `metrics.json`. Opciones: `--models rf xgboost logreg`, `--n-iter`, `--n-jobs` (1 por defecto; más procesos gastan más memoria), `--output`, `--train-csv`.

## Predecir

```bash
uv run python -m src.predict --model artifacts/xgboost.joblib --input test.csv --output predictions.csv
```

Escribe `prediction` (0/1) y `churn_probability` por fila, en el orden de la entrada. El CSV necesita las columnas de `train.csv` (`churned` puede faltar).

Desde Python:

```python
import joblib
import pandas as pd

from src.preprocessing import add_tenure_features

pipeline = joblib.load("artifacts/xgboost.joblib")
users = add_tenure_features(pd.read_csv("test.csv"))
probabilities = pipeline.predict_proba(users)[:, 1]
```

Carga solo modelos que hayas entrenado tú: un `.joblib` ejecuta código al abrirse.

## Problemas típicos

- **`Library not loaded: libomp.dylib`**: `brew install libomp`.
- **El entrenamiento completo tarda demasiado**: usa `--models xgboost logreg`; el Random Forest es el lento.
- **Se queda sin memoria**: baja `--n-jobs` a 1.

## Datos

`train.csv` (125.000 filas) y `test.csv` (75.000, sin etiqueta). El target es `churned`; `customer_id` no se usa.

- **Numéricas**: edad, horas semanales, duración media de sesión, tasa de salto, canciones y canciones únicas por semana, pausas, artistas favoritos, amigos, listas creadas y compartidas, notificaciones abiertas y antigüedad (derivada de `signup_date`, que viene como días negativos desde el alta).
- **Categóricas**: estado, tipo de suscripción, plan de pago, método de pago y nivel de consultas a soporte.

## Notebook

`modelochurd.ipynb` es el análisis exploratorio original, con sus gráficas y resultados guardados (AUC-ROC 0,9347 con Random Forest). Usa otra codificación de variables y versiones anteriores de las librerías, por eso sus cifras no coinciden con las de arriba. En esas salidas guardadas, la búsqueda de Random Forest y XGBoost puntuaba `nan` en todos los candidatos, así que no llegó a elegir hiperparámetros (de ahí el 0,873 de XGBoost). El código del notebook ya está corregido; las salidas no se han regenerado.

```bash
uv run --group notebook jupyter lab modelochurd.ipynb
```

## Estructura

```
src/
  config.py          columnas, rutas e hiperparámetros
  preprocessing.py   antigüedad, escalado y one-hot
  train.py           búsqueda de hiperparámetros y artefactos
  predict.py         inferencia
  eval.py            métricas
tests/               preprocesado y ciclo entrenar + predecir
```

## Licencia

[MIT](./LICENSE).

## Autor

**Jesús Beleño** — [LinkedIn](https://www.linkedin.com/in/jesus-beleno/) · [@jbeleno](https://github.com/jbeleno)
